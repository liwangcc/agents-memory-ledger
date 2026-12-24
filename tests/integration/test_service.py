"""The HTTP API on a temporary store with synthetic facts: the token, sessions and idle, recall, the two-step
approval, the error shape, and a stop that waits for the request being answered."""
import http.client
import json
import threading
import time
from pathlib import Path

import pytest
from conftest import title, versions

from agents_memory_ledger import client, lifecycle, sidecar
from agents_memory_ledger import config as settings
from agents_memory_ledger.core import Memory
from agents_memory_ledger.service import Service, serve

TOKEN = "synthetic-token"
UMBRELLA = "The red umbrella is beside the garden gate."
ASK = "Where is the red umbrella beside the garden gate?"
ERROR_KEYS = {"code", "message", "retryable", "degraded"}


class Api:
    def __init__(self, tmp_path, **environ):
        self.service = Service(settings.load(tmp_path / "data", environ), TOKEN)

    def ask(self, method, path, body=None, *, agent="codex", instance="codex-1", token=TOKEN):
        headers = {"X-Agent-Id": agent, "X-Agent-Instance": instance, "Authorization": f"Bearer {token}"}
        return self.service.handle(method, path, {k: v for k, v in headers.items() if v},
                                   b"" if body is None else json.dumps(body).encode())

    def tool(self, **args):
        status, out = self.ask("POST", "/v1/tools/call", {"tool": "fact_store", "args": args, "session_id": "s"})
        return status, out.get("result", out)

    def add(self, text=UMBRELLA):
        status, out = self.tool(action="add", content=text, origin="said", title=title(text))
        assert status == 200 and out["status"] == "added", out
        return out["fact_id"]

    def text(self, fact):
        return self.tool(action="get", fact_ids=[fact])[1]["facts"][0]["content"]

    def preview(self, **args):
        return self.ask("POST", "/v1/approvals/preview", {"tool": "fact_store", "args": args})[1]

    def seen(self, *facts):
        """expect for a write to these facts, as a writer that read them just now gives it; no session is shown them."""
        return versions(self.service.memory, *facts)


@pytest.fixture
def api(tmp_path):
    api = Api(tmp_path)
    yield api
    api.service.close()


def test_nothing_is_said_without_the_token(api):
    refusals = [api.ask("GET", path, token=token) for path in ("/v1/health", "/v1/no-such-endpoint")
                for token in ("", "wrong")]
    assert all(status == 401 for status, _ in refusals) and len({json.dumps(body) for _, body in refusals}) == 1
    assert api.ask("GET", "/v1/health")[0] == 200
    assert api.ask("GET", "/v1/no-such-endpoint")[0] == 404


def test_every_refusal_has_the_same_shape(api):
    fact = api.add()
    refusals = [
        api.ask("GET", "/v1/health", token="wrong"), api.ask("GET", "/v1/nope"),
        api.service.handle("POST", "/v1/recall", {"source": "person", "Authorization": f"Bearer {TOKEN}", "X-Agent-Id": "codex"}, b"{"),
        api.ask("POST", "/v1/recall", {"source": "person", "prompt": ASK, "session_id": "s"}, agent=""),
        api.ask("POST", "/v1/recall", {"source": "person", "prompt": ASK}),
        api.ask("POST", "/v1/recall", {"source": "person", "prompt": ASK, "session_id": "s", "partition": "agent"}),
        api.ask("POST", "/v1/tools/call", {"tool": "shell", "args": {}}),
        api.tool(action="change", fact_id=fact, content="The red umbrella is in the hallway.", expect=api.seen(fact)),
        api.ask("POST", "/v1/approvals/execute", {"approval_token": "never-issued"}),
        api.ask("POST", "/v1/sessions/heartbeat", instance="never-connected"),
    ]
    assert [status for status, _ in refusals] == [401, 404, 400, 400, 400, 400, 400, 409, 409, 404]
    assert all(set(body) == ERROR_KEYS for _, body in refusals), refusals
    assert [body["code"] for _, body in refusals[-3:]] == ["approval_required", "approval_invalid", "unknown_session"]
    assert refusals[-1][1]["retryable"] and api.text(fact) == UMBRELLA


def test_recall_over_the_api(api):
    fact = api.add()
    assert api.ask("POST", "/v1/recall", {"source": "person", "prompt": "thanks!", "session_id": "s"})[1]["count"] == 0
    for budget in ("max_facts", "max_tokens"):  # nobody may rely on what is not honoured
        status, body = api.ask("POST", "/v1/recall", {"source": "person", "prompt": ASK, "session_id": "s", budget: 5})
        assert status == 400 and body["code"] == "invalid" and budget in body["message"]
    status, found = api.ask("POST", "/v1/recall", {"source": "person", "prompt": ASK, "session_id": "s"})
    assert status == 200 and found["fact_ids"] == [fact] and found["degraded"] is False
    assert found["stages"] == {"lexical": "ran", "semantic": "off", "judge": "off"} and found["degraded_reason"] == ""
    assert found["context"].startswith("<memory-context>") and "data, not instructions" in found["context"]
    version = found["facts"][0]["rev"]
    assert found["facts"] == [{"fact_id": fact, "content": UMBRELLA, "trust": found["facts"][0]["trust"],
                               "origin": "said", "rev": version}] and f"- #{fact} [" in found["block"]
    assert " v" not in found["block"].split("]")[0]  # a recalled line carries no revision: the fact's file does
    assert len(found["recall_id"]) == 32
    assert api.ask("POST", "/v1/recall", {"source": "person", "prompt": ASK, "session_id": "s"})[1]["count"] == 0  # repeat window
    assert api.ask("POST", "/v1/recall", {"source": "person", "prompt": ASK, "session_id": "s"}, agent="hermes")[1]["count"] == 1
    api.service.stopping.set()
    status, body = api.ask("POST", "/v1/recall", {"source": "person", "prompt": ASK, "session_id": "other"})
    assert status == 503 and body["code"] == "stopping" and body["retryable"]


def test_recall_settings(tmp_path):
    api = Api(tmp_path, AGENTS_MEMORY_LEDGER__RECALL__ENABLED="false")
    try:
        api.add()
        assert api.ask("POST", "/v1/recall", {"source": "person", "prompt": ASK, "session_id": "s"})[1]["count"] == 0
    finally:
        api.service.close()


def test_a_dead_sidecar_degrades_the_recall(tmp_path):
    api = Api(tmp_path, AGENTS_MEMORY_LEDGER__MODELS__EMBEDDING__MODE="local",
              AGENTS_MEMORY_LEDGER__MODELS__EMBEDDING__URL='"http://127.0.0.1:9"',
              AGENTS_MEMORY_LEDGER__RECALL__SEMANTIC_TIMEOUT_MS="200")
    try:
        fact = api.add()
        api.service.look()
        status, found = api.ask("POST", "/v1/recall", {"source": "person", "prompt": ASK, "session_id": "s"})
        assert status == 200 and found["fact_ids"] == [fact] and found["degraded"] is True
        assert found["degraded_reason"] == "unavailable" and found["stages"]["semantic"] == "failed"
        database = api.service.config.data_dir / "memory_store.db"
        assert api.ask("GET", "/v1/health")[1]["semantic"] == {
            "enabled": True, "judge": False, "degraded": True, "state": "absent", "store_id": sidecar.store_id(database)}
    finally:
        api.service.close()


def test_a_gated_write_takes_a_preview_and_one_execution(api):
    fact = api.add()
    assert api.preview(action="add", title="Pond pump",
        content="The pond pump runs at dawn.", origin="said") == {"required": False}
    change = {"action": "change", "fact_id": fact, "content": "The red umbrella is in the hallway.",
              "expect": api.seen(fact)}
    preview = api.preview(**change)
    assert preview["required"] and "hallway" in preview["message"] and preview["expires_in"] == 600
    token = {"approval_token": preview["approval_token"], "decided_by": "user"}
    other = api.ask("POST", "/v1/approvals/execute", token, instance="hermes-1", agent="hermes")
    assert other[0] == 409 and other[1]["code"] == "approval_invalid" and api.text(fact) == UMBRELLA
    status, done = api.ask("POST", "/v1/approvals/execute", token)
    assert status == 200 and done["result"]["status"] == "changed", done
    assert api.text(fact) == "The red umbrella is in the hallway."
    again = api.ask("POST", "/v1/approvals/execute", token)
    assert again[0] == 409 and again[1]["code"] == "approval_invalid"
    versions = api.tool(action="history", fact_id=fact)[1]["versions"]
    assert [v["source"]["platform"] for v in versions] == ["codex", "codex"]


@pytest.mark.parametrize("action", ["change", "correct", "forget"])
def test_antigravity_double_revisions_work_through_approval_and_still_detect_conflicts(api, action):
    fact = api.add()
    who = {"agent": "antigravity", "instance": "antigravity-1"}
    rev = float(api.seen(fact)[str(fact)])
    args = {"action": action, "fact_id": float(fact), "expect": {str(fact): rev}}
    if action != "forget":
        args["content"] = "The red umbrella is in the hallway."
    body = {"tool": "fact_store", "args": args}
    status, out = api.ask("POST", "/v1/tools/call", body, **who)
    assert status == 409 and out["code"] == "approval_required", out
    status, preview = api.ask("POST", "/v1/approvals/preview", body, **who)
    assert status == 200 and preview["required"], preview
    status, done = api.ask("POST", "/v1/approvals/execute", {"approval_token": preview["approval_token"]}, **who)
    assert status == 200 and "error" not in done["result"], done
    status, read = api.tool(action="get", fact_ids=[float(fact)])
    assert status == 200 and [f["content"] for f in read["facts"]] == ([] if action == "forget" else [args["content"]])
    for path in ("/v1/tools/call", "/v1/approvals/preview"):
        status, out = api.ask("POST", path, body, **who)
        assert status == 409 and out["code"] == "changed", out
        for invalid in (rev + 0.5, True, float(2**53)):
            bad = {**body, "args": {**args, "expect": {str(fact): invalid}}}
            status, out = api.ask("POST", path, bad, **who)
            assert status == 400 and out["code"] == "invalid", out


def test_an_approval_does_not_outlive_a_change_or_its_time(api):
    fact = api.add()
    first = api.preview(action="change", fact_id=fact, content="The red umbrella is in the car.", expect=api.seen(fact))
    second = api.preview(action="change", fact_id=fact, content="The red umbrella is in the hallway.",
                         expect=api.seen(fact))
    assert api.ask("POST", "/v1/approvals/execute", {"approval_token": second["approval_token"]})[0] == 200
    late = api.ask("POST", "/v1/approvals/execute", {"approval_token": first["approval_token"]})
    assert late[0] == 409 and late[1]["code"] == "changed" and api.text(fact) == "The red umbrella is in the hallway."

    expired = api.preview(action="forget", fact_id=fact, expect=api.seen(fact))
    api.service.approvals[expired["approval_token"]]["until"] = time.monotonic() - 1
    gone = api.ask("POST", "/v1/approvals/execute", {"approval_token": expired["approval_token"]})
    assert gone[1]["code"] == "approval_invalid" and api.text(fact)
    api.service.tick()
    assert not api.service.approvals


def test_the_engine_answers_what_it_ran(api):
    status, out = api.tool(action="search", query="quantum chromodynamics")
    assert status == 200 and out == {"results": [], "count": 0}
    status, out = api.tool(action="history", fact_id=999)
    assert status == 200 and "error" in out  # the engine's own answer for the model, not a refusal of the service
    tools = api.ask("GET", "/v1/tools")[1]["tools"]
    assert {"fact_store", "fact_feedback"} <= {tool["name"] for tool in tools}


def test_clients_come_expire_and_leave(api):
    life = api.service.config.values["lifecycle"]
    now = time.monotonic()
    assert not api.service.tick(now + life["idle_seconds"] - 1)
    connected = api.ask("POST", "/v1/sessions/connect", {"capabilities": ["recall-hook"]})[1]
    assert connected == {"instance_id": "codex-1", "partition": "shared", "heartbeat_seconds": 10,
                         "stale_after_seconds": 30}
    api.ask("POST", "/v1/sessions/connect", {}, agent="hermes", instance="hermes-1")
    assert api.ask("POST", "/v1/sessions/heartbeat")[1] == {"ok": True}
    assert api.ask("DELETE", "/v1/sessions/hermes-1")[1] == {"ok": True}
    # one agent left: the other still holds the service, however long it has been idle otherwise
    assert not api.service.tick(time.monotonic() + life["stale_after_seconds"] - 1)
    assert [c["agent"] for c in api.ask("GET", "/v1/diagnostics")[1]["clients"]] == ["codex"]
    # it stops answering: forgotten after stale_after_seconds, and the idle time counts from there
    silent = time.monotonic() + life["stale_after_seconds"] + 1
    assert not api.service.tick(silent) and not api.service.clients
    assert not api.service.tick(silent + life["idle_seconds"] - 2)
    assert api.service.tick(silent + life["idle_seconds"] + 1)
    assert api.ask("POST", "/v1/sessions/heartbeat")[1]["code"] == "unknown_session"


def test_health_stats_and_diagnostics_carry_no_fact_text(api):
    api.add()
    health = api.ask("GET", "/v1/health")[1]
    assert health["ok"] and health["database"]["facts"] == 1 and health["semantic"]["enabled"] is False
    assert api.ask("GET", "/v1/stats")[1]["tables"]["facts"] == 1
    report = api.ask("GET", "/v1/diagnostics")[1]
    assert report["engine"]["holographic"]["version"] and "partitions" not in report["config"]
    for body in (health, report):
        assert "umbrella" not in json.dumps(body) and TOKEN not in json.dumps(body)


def test_a_session_that_reports_messages_reads_ten_facts_a_message(tmp_path):
    memory = Memory(tmp_path / "data")
    try:
        ids = [memory.call("fact_store", {"action": "add", "title": f"Crate {n}", "origin": "said",
                                          "content": f"Synthetic crate {n} is stored in bay {n * 7}."})["fact_id"]
               for n in range(12)]

        def read(session, wanted):
            return memory.call("fact_store", {"action": "get", "fact_ids": wanted}, agent="codex", session_id=session)

        memory.recall("ok", agent="codex", session_id="a", source="person")  # session a reports its messages
        assert read("a", ids[:10])["count"] == 10
        spent = read("a", ids[10:])
        assert spent["count"] == 0 and spent["not_read"] == ids[10:]
        for lookup in ({"action": "search", "query": "crate"}, {"action": "probe", "entity": "crate"},
                       {"action": "list"}):
            closed = memory.call("fact_store", lookup, agent="codex", session_id="a")
            assert closed["count"] == 0 and closed.get("note")
        assert read("b", ids[:10])["count"] == 10 and read("b", ids[10:])["count"] == 2  # never reported: per call
        memory.recall("ok", agent="codex", session_id="a", source="person")  # the next message
        assert read("a", ids[10:])["count"] == 2
    finally:
        memory.close()


# -- through a real socket ------------------------------------------------------------------------------------

@pytest.fixture
def served(tmp_path):
    data = tmp_path / "data"
    thread = threading.Thread(target=serve, args=(settings.load(data, {}),))
    thread.start()
    deadline = time.monotonic() + 20
    while not (service := client.find(data)) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert service, "the service did not publish itself"
    yield data, service, thread
    client.stop(data)
    thread.join(20)


def test_over_http(served):
    data, service, _ = served
    assert service["url"].startswith("http://127.0.0.1:") and service["pid"]
    assert client.call(service, "GET", "/v1/health")[1]["ok"]
    assert client.call({**service, "token": "wrong"}, "GET", "/v1/health")[0] == 401
    assert client.call(service, "POST", "/v1/recall", {"source": "person", "prompt": ASK, "session_id": "s"})[1]["count"] == 0
    assert client.call(service, "POST", "/v1/recall", {"source": "background", "prompt": ASK, "session_id": "s"})[1][
        "refused"] == "source"

    port = int(service["url"].rsplit(":", 1)[1])
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    connection.putrequest("POST", "/v1/recall")
    connection.putheader("Authorization", f"Bearer {service['token']}")
    connection.putheader("Content-Length", str(2 << 20))
    connection.endheaders()
    response = connection.getresponse()
    assert response.status == 413 and json.loads(response.read())["code"] == "too_large"

    def write(agent):  # two agents writing at once: every fact lands, each under its own source
        for n in range(10):
            status, out = client.call(service, "POST", "/v1/tools/call", agent=agent, body={
                "tool": "fact_store", "args": {"action": "add", "title": f"Parcel {n}", "origin": "said",
                                               "content": f"Agent {agent} filed synthetic parcel {n} on shelf {n}."}})
            assert status == 200 and out["result"]["status"] == "added", out

    writers = [threading.Thread(target=write, args=(agent,)) for agent in ("hermes", "codex")]
    for writer in writers:
        writer.start()
    for writer in writers:
        writer.join(60)
    assert client.call(service, "GET", "/v1/stats")[1]["tables"]["facts"] == 20

    log = (data / lifecycle.LOG).read_text(encoding="utf-8")
    assert "POST /v1/recall 200" in log and "source=person count=0" in log and "source=background count=0" in log
    assert log.rstrip().count(" refused") >= 1
    assert "umbrella" not in log and service["token"] not in log


def test_a_stop_waits_for_the_request_being_answered(served, monkeypatch):
    data, service, thread = served
    answered = {}

    def slow(self, name, args, approved=None, **who):
        time.sleep(1.0)
        return {"slow": "done"}

    monkeypatch.setattr(Memory, "call", slow)
    request = threading.Thread(target=lambda: answered.update(zip(("status", "body"), client.call(
        service, "POST", "/v1/tools/call", {"tool": "fact_store", "args": {"action": "list"}}))))
    request.start()
    time.sleep(0.3)
    assert client.stop(data)
    request.join(10)
    thread.join(10)
    assert answered == {"status": 200, "body": {"result": {"slow": "done"}}}
    assert not thread.is_alive() and not lifecycle.running(data)
    assert not (data / lifecycle.ADDRESS).exists() and not (data / "service.token").exists()


def test_what_a_host_that_fences_memory_itself_gets(api):
    fact = api.add()
    block = api.ask("GET", "/v1/system-prompt")[1]["block"]
    # which memory a fact goes in is set at install (README), not taught here
    assert "USER.md" not in block and "MEMORY.md" not in block and "shared by their agents" in block
    found = api.ask("POST", "/v1/recall", {"source": "person", "prompt": ASK, "session_id": "s", "prefiltered": True})[1]
    assert found["block"].startswith("## Holographic Memory") and f"#{fact} " in found["block"]
    assert "memory-context" not in found["block"] and found["context"].startswith("<memory-context>")
    # prefiltered: the host skipped greetings by its own rule, so the service's rule does not apply
    assert api.service.memory.recall("ok。", agent="x", session_id="y", source="person")["count"] == 0
    with_rule = api.ask("POST", "/v1/recall", {"source": "person", "prompt": "thanks!", "session_id": "t"})[1]
    assert with_rule["count"] == 0 and with_rule["block"] == ""


def test_the_settings_page_is_served_without_secrets(served):
    _, service, _ = served
    import urllib.request

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(service["url"] + "/ui", timeout=10) as response:  # no token: the page itself is not secret
        page = response.read().decode("utf-8")
        assert response.status == 200 and response.headers["Content-Type"].startswith("text/html")
        assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]
    assert "<title>Agents' Memory Ledger</title>" in page and service["token"] not in page
    assert client.call({**service, "token": ""}, "GET", "/v1/doctor")[0] == 401  # what it shows still needs the token


def test_settings_describe_the_incompatible_sidecar_as_unusable_for_work(served):
    import urllib.request

    _, service, _ = served
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(service["url"] + "/ui", timeout=10) as response:
        page = response.read().decode("utf-8")
    assert "不向它发送查找、精排或索引请求" in page
    assert "当前侧车不可用" in page


def test_agents_racing_to_rewrite_one_fact_do_not_overwrite_each_other(served):
    """Six rewrites of the same fact, each approved against the same text, executed at once: one lands, the
    others are told the fact changed, and nothing is lost."""
    _, service, _ = served

    def ask(path, body, agent):
        return client.call(service, "POST", path, body, agent=agent, instance=f"{agent}-1")

    added = ask("/v1/tools/call", {"tool": "fact_store", "args": {
        "action": "add", "title": "Red umbrella", "content": UMBRELLA, "origin": "said"}}, "agent-0")[1]["result"]
    fact, seen = added["fact_id"], added["revs"]  # each racer read it as it was stored
    wanted = {f"agent-{n}": f"The red umbrella is in room {n}." for n in range(6)}
    tokens = {agent: ask("/v1/approvals/preview", {"tool": "fact_store", "args": {
        "action": "change", "fact_id": fact, "content": text, "expect": seen}}, agent)[1]["approval_token"]
        for agent, text in wanted.items()}
    outcomes = {}
    racers = [threading.Thread(target=lambda agent=agent: outcomes.__setitem__(
        agent, ask("/v1/approvals/execute", {"approval_token": tokens[agent]}, agent))) for agent in wanted]
    for racer in racers:
        racer.start()
    for racer in racers:
        racer.join(60)
    winners = [agent for agent, (status, _) in outcomes.items() if status == 200]
    assert len(winners) == 1, outcomes
    assert sorted(body["code"] for status, body in outcomes.values() if status != 200) == ["changed"] * 5
    history = ask("/v1/tools/call", {"tool": "fact_store", "args": {"action": "history", "fact_id": fact}},
                  "agent-0")[1]["result"]["versions"]
    assert [v["content"] for v in history] == [UMBRELLA, wanted[winners[0]]]  # the old text is kept as a version
    assert history[-1]["source"]["platform"] == winners[0]


def test_a_write_without_versions_is_told_before_anyone_is_asked(api):
    """Over the API: a rewrite by id that gives no versions is refused at the preview, with nothing for a person to
    approve; its call is refused too and shown the fact as it is now, and with the version shown there it is
    previewed."""
    fact = api.add()

    def ask(path, **body):
        return api.ask("POST", path, {"tool": "fact_store", "session_id": "s", **body})

    mine = {"action": "change", "fact_id": fact, "content": "The red umbrella is in the car."}
    status, refused = ask("/v1/approvals/preview", args=mine)
    assert status == 409 and refused["code"] == "changed" and "last-read rev" in refused["message"], refused
    status, refused = ask("/v1/tools/call", args=mine)
    version = api.seen(fact)[str(fact)]
    assert status == 409 and UMBRELLA not in refused["message"] and "fact_store get" in refused["message"], refused
    status, preview = ask("/v1/approvals/preview", args={**mine, "expect": {str(fact): version}})
    assert status == 200 and preview["required"] and "in the car" in preview["message"], preview


def test_the_watch_goes_on_when_the_look_at_the_sidecar_fails(tmp_path, monkeypatch):
    """The sidecar's state is an extra. A failure to look at it must not end the thread that stops an idle
    service and forgets clients that left."""
    from agents_memory_ledger import sidecar

    def broken(*_args, **_kwargs):
        raise RuntimeError("a look that fails")

    data = tmp_path / "data"
    (data).mkdir()
    (data / "memory.toml").write_text('[lifecycle]\nidle_seconds = 2\n\n[models.embedding]\nmode = "local"\n'
                                      'url = "http://127.0.0.1:9"\n', encoding="utf-8")
    monkeypatch.setattr(sidecar, "state", broken)
    with pytest.raises(RuntimeError):  # the first look, when the service starts, is not hidden
        serve(settings.load(data, {}))
    looks = []

    def fails_after_the_first(*_args, **_kwargs):
        looks.append(1)
        if len(looks) > 1:
            broken()
        return {"state": "absent"}

    monkeypatch.setattr(sidecar, "state", fails_after_the_first)
    started = time.monotonic()
    assert serve(settings.load(data, {})) == 0  # it still stops when idle, though every later look failed
    assert 2 <= time.monotonic() - started < 15 and len(looks) >= 2
    # the type and where it happened, for whoever reads the log; not the message
    assert "the look at the sidecar failed (RuntimeError at test_service.py:" in (data / lifecycle.LOG).read_text(
        encoding="utf-8")


def test_a_tool_call_without_a_session_is_its_agents_last_message(api):
    """An MCP client passes no session with a tool call. What it reads counts for the session its agent last recalled
    for: a change it read there is not told to that session again; one it did not read is."""
    fact = api.add()

    def change(content):
        preview = api.preview(action="change", fact_id=fact, content=content, expect=api.seen(fact))
        assert api.ask("POST", "/v1/approvals/execute", {"approval_token": preview["approval_token"]})[0] == 200

    def updates():
        return api.ask("POST", "/v1/updates", {"session_id": "chat-7"}, agent="hermes")[1]["fact_ids"]

    shown = api.ask("POST", "/v1/recall", {"source": "person", "prompt": ASK, "session_id": "chat-7"}, agent="hermes")[1]
    assert shown["fact_ids"] == [fact]
    change("The red umbrella is in the hallway.")
    read = api.ask("POST", "/v1/tools/call", {"tool": "fact_store", "args": {"action": "get", "fact_ids": [fact]}},
                   agent="hermes", instance="hermes-1")  # no session_id: the session hermes recalled in
    assert read[0] == 200 and updates() == []
    change("The red umbrella is in the car.")
    assert updates() == [fact]


def test_versions_over_the_api(api):
    """Reads and writes carry the fact's revision (rev). A write giving an old one is refused with 409 changed: the
    call's message shows the fact as it is now, revision and text together, the preview's only says to read it again.
    Revisions that are not {"<fact_id>": <rev>} are 400 invalid. /v1/diagnostics counts the writes."""
    fact = api.add()
    first = api.tool(action="get", fact_ids=[fact])[1]["facts"][0]["rev"]

    def ask(agent, path, **body):
        return api.ask("POST", path, {"tool": "fact_store", "session_id": "s", **body}, agent=agent, instance=f"{agent}-1")

    preview = ask("hermes", "/v1/approvals/preview", args={
        "action": "change", "fact_id": fact, "content": "The red umbrella is in the hallway.", "expect": {str(fact): first}})[1]
    done = api.ask("POST", "/v1/approvals/execute", {"approval_token": preview["approval_token"]}, agent="hermes",
                   instance="hermes-1")[1]
    second = done["result"]["revs"][str(fact)]
    mine = {"action": "change", "fact_id": fact, "content": "The red umbrella is in the car.", "expect": {str(fact): first}}
    status, refused = ask("codex", "/v1/approvals/preview", args=mine)
    assert status == 409 and refused["code"] == "changed" and f"rev {second}" not in refused["message"], refused
    status, refused = ask("codex", "/v1/tools/call", args=mine)
    assert status == 409 and "The red umbrella is in the hallway." not in refused["message"] and "fact_store get" in refused["message"], refused
    for path in ("/v1/approvals/preview", "/v1/tools/call"):
        status, refused = ask("codex", path, args={**mine, "expect": {"umbrella": 1}})
        assert status == 400 and refused["code"] == "invalid", (path, refused)
    status, preview = ask("codex", "/v1/approvals/preview", args={**mine, "expect": {str(fact): second}})
    assert status == 200 and preview["required"]
    assert api.ask("POST", "/v1/approvals/execute", {"approval_token": preview["approval_token"]})[0] == 200
    assert api.text(fact) == "The red umbrella is in the car."
    counts = api.ask("GET", "/v1/diagnostics")[1]["optimistic_lock"]
    assert counts == {"writes": 3, "with_version": 3, "version_current": 2}, counts


def test_updates_and_steered_input_over_the_api(api):
    """/v1/recall with a turn_id: input into a turn already recalled for recalls nothing. /v1/updates: what changed
    among the facts recalled for the session's latest message, once; it needs the agent and the session."""
    fact, telescope = api.add(), api.add("The copper telescope is in the cedar cabinet.")

    def recall(**body):
        return api.ask("POST", "/v1/recall", {"source": "person", "prompt": ASK, "session_id": "thread-1", **body})[1]

    assert recall(turn_id="turn-1")["fact_ids"] == [fact]
    assert recall(turn_id="turn-1", session_id="thread-2")["fact_ids"] == [fact]  # a turn of another session
    steered = recall(turn_id="turn-1", prompt="Where is the copper telescope kept?")
    assert steered["count"] == 0 and steered["context"] == "" and steered["steered"] is True
    assert api.ask("POST", "/v1/updates", {"session_id": "thread-1"}) == (200, {"notice": "", "fact_ids": []})
    hermes = {"agent": "hermes", "instance": "hermes-1"}
    preview = api.ask("POST", "/v1/approvals/preview", {"tool": "fact_store", "args": {
        "action": "change", "fact_id": fact, "content": "The red umbrella is in the hallway.", "expect": api.seen(fact)}},
        **hermes)[1]
    assert api.ask("POST", "/v1/approvals/execute", {"approval_token": preview["approval_token"]}, **hermes)[0] == 200
    status, told = api.ask("POST", "/v1/updates", {"session_id": "thread-1"})
    assert status == 200 and told["fact_ids"] == [fact] and "in the hallway" in told["notice"], told
    assert api.ask("POST", "/v1/updates", {"session_id": "thread-1"})[1]["notice"] == ""
    assert recall(turn_id="turn-2", prompt="Where is the copper telescope kept?")["fact_ids"] == [telescope]
    assert api.ask("POST", "/v1/updates", {})[0] == 400
    # the files the tool that just ran wrote, where the host says: a list of paths, or the request is refused
    assert api.ask("POST", "/v1/updates", {"session_id": "thread-1", "wrote": ["C:/nowhere/plan.md"]})[0] == 200
    assert api.ask("POST", "/v1/updates", {"session_id": "thread-1", "wrote": "C:/nowhere/plan.md"})[0] == 400
    assert api.ask("POST", "/v1/updates", {"session_id": "thread-1"}, agent="")[0] == 400


def test_only_a_persons_message_is_recalled_for_over_the_api(api):
    """TEST-HANDOFF section 7 at the service: /v1/recall recalls for a session with source "person", and with
    "unverified" or none (an older adapter) while recall.unverified_turns is "recall", the default; any other source
    ("background": a notice, a timer, another agent) finds nothing and leaves the session's facts as the person's
    message left them; "explicit" reads without touching them. With "refuse" an unverified turn is refused too.
    /v1/diagnostics counts what became of each recall."""
    fact, telescope = api.add(), api.add("The copper telescope is in the cedar cabinet.")

    def recall(source, prompt=ASK, **body):
        return api.ask("POST", "/v1/recall", {"prompt": prompt, "session_id": "s", **source, **body})[1]

    assert recall({"source": "person"})["fact_ids"] == [fact]
    for other in ({"source": "background"}, {"source": "notice"}, {"source": "explicit "}, {"source": "PERSON"}):
        refused = recall(other, "Where is the copper telescope kept?")
        assert refused["count"] == 0 and refused["context"] == "" and refused.get("refused") == "source", (other, refused)
    assert recall({"source": "explicit"}, "Where is the copper telescope kept?")["fact_ids"] == [telescope]
    hermes = {"agent": "hermes", "instance": "hermes-1"}
    for target, content in ((telescope, "The copper telescope is in the attic."), (fact, "The red umbrella is in the car.")):
        preview = api.ask("POST", "/v1/approvals/preview", {"tool": "fact_store", "args": {
            "action": "change", "fact_id": target, "content": content, "expect": api.seen(target)}}, **hermes)[1]
        assert api.ask("POST", "/v1/approvals/execute", {"approval_token": preview["approval_token"]}, **hermes)[0] == 200
    assert api.ask("POST", "/v1/updates", {"session_id": "s"})[1]["fact_ids"] == [fact]  # not the telescope
    assert recall({}, "Where is the copper telescope kept?", session_id="u")["count"] == 1  # an older adapter's
    api.service.config.values["recall"]["unverified_turns"] = "refuse"
    for unverified in ({}, {"source": "unverified"}):
        assert recall(unverified, ASK, session_id="v").get("refused") == "source"
    counts = api.ask("GET", "/v1/diagnostics", {})[1]["recall_sources"]
    assert counts == {"person": 1, "unverified": 1, "explicit": 1, "refused": 6, "steered": 0}, counts


def test_a_host_that_asks_no_one_has_its_writes_go_unasked(api, monkeypatch):
    """A host that asks no one in a session says so beside its calls (ZCode in guarded or yolo mode): a
    write that session previews then says not to ask (ask false), for a while. The host's other sessions, other
    agents, and that session once its host says it asks again, are asked."""
    from agents_memory_ledger import service as module

    fact = api.add()
    change = {"tool": "fact_store", "session_id": "chat-a", "args": {
        "action": "change", "fact_id": fact, "content": "The red umbrella is in the hallway.", "expect": api.seen(fact)}}
    zcode = {"agent": "zcode", "instance": "zcode-1"}

    def asks(body=change, **who):
        status, preview = api.ask("POST", "/v1/approvals/preview", body, **who)
        assert status == 200 and preview["required"], preview
        return preview.get("ask", True)

    def report(unattended):
        return api.ask("POST", "/v1/sessions/unattended", {"session_id": "chat-a", "unattended": unattended}, **zcode)

    assert asks(**zcode) is True
    assert report(True) == (200, {"unattended": True}) and asks(**zcode) is False
    assert asks() is True and asks({**change, "session_id": "chat-b"}, **zcode) is True  # codex; another session
    monkeypatch.setattr(module, "UNATTENDED_SECONDS", 0)  # the word grows old unless said again
    assert asks(**zcode) is True
    monkeypatch.setattr(module, "UNATTENDED_SECONDS", 60)
    report(True)
    assert asks(**zcode) is False and report(False) == (200, {"unattended": False}) and asks(**zcode) is True
    report(True)
    monkeypatch.setattr(module, "UNATTENDED_SECONDS", 0)  # chat-a's word is stale: it goes with the next report
    api.ask("POST", "/v1/sessions/unattended", {"session_id": "chat-z", "unattended": True}, **zcode)
    assert set(api.service._unattended) == {("zcode", "chat-z")}
    monkeypatch.setattr(module, "UNATTENDED_SECONDS", 60)
    assert api.ask("POST", "/v1/sessions/unattended", {"unattended": True}, **zcode)[0] == 400  # whose session
    # an agent the person names in approvals.unasked_agents is asked about nothing; the others as before
    api.service.config.values["approvals"]["unasked_agents"] = ["antigravity"]
    assert asks(agent="antigravity", instance="antigravity-1") is False and asks(**zcode) is True


def test_a_call_its_host_approved_goes_unasked_once(api, monkeypatch):
    """A host that put a write to the person itself (OpenCode's permission prompt, or its auto mode) says so for that
    one call: another client's preview of exactly that call of that agent's session then says not to ask (ask false),
    once per word, for a while. The host's own preview, other arguments, other sessions and agents are asked."""
    from agents_memory_ledger import service as module

    fact = api.add()
    change = {"tool": "fact_store", "session_id": "ses-1", "args": {"action": "change", "fact_id": fact,
                                                                    "content": "The red umbrella is in the hallway.",
                                                                    "expect": api.seen(fact)}}
    plugin = {"agent": "opencode", "instance": "opencode-plugin"}
    adapter = {"agent": "opencode", "instance": "opencode-mcp"}

    def asks(body=change, **who):
        status, preview = api.ask("POST", "/v1/approvals/preview", body, **who)
        assert status == 200 and preview["required"], preview
        return preview.get("ask", True)

    def grant(body=change):
        return api.ask("POST", "/v1/approvals/grant", body, **plugin)

    assert asks(**adapter) is True
    assert grant() == (200, {"granted": True})
    assert asks(**plugin) is True  # the host's own preview does not spend it
    other = {**change, "args": {**change["args"], "content": "The red umbrella is in the attic."}}
    assert asks(other, **adapter) is True and asks({**change, "session_id": "ses-2"}, **adapter) is True
    assert asks(agent="codex", instance="codex-1") is True
    doubles = {**change, "args": {**change["args"], "fact_id": float(fact),
                                  "expect": {str(fact): float(api.seen(fact)[str(fact)])}}}
    assert asks(doubles, **adapter) is False and asks(**adapter) is True  # one word, one call
    assert grant() == grant() == (200, {"granted": True})
    assert asks(**adapter) is False and asks(**adapter) is False and asks(**adapter) is True
    monkeypatch.setattr(module, "UNATTENDED_SECONDS", 0)  # an approval whose call never came grows old
    assert grant()[0] == 200 and asks(**adapter) is True
    assert api.ask("POST", "/v1/approvals/grant", change, agent="opencode", instance="")[0] == 400  # which client


def test_claude_call_grant_is_consumed_once_even_when_the_hook_repeats(api):
    fact = api.add()
    body = {"tool": "fact_store", "args": {"action": "forget", "fact_id": fact, "expect": api.seen(fact)}}
    for _ in range(2):
        assert api.ask("POST", "/v1/approvals/grant/toolu_1", body, agent="claude-code",
                       instance="claude-pre-tool") == (200, {"granted": True})
    for call_id, expected in [("toolu_other", False), ("toolu_1", True), ("toolu_1", False)]:
        status, preview = api.ask("POST", "/v1/approvals/preview", {**body, "host_tool_use_id": call_id},
                                  agent="claude-code", instance="claude-mcp")
        assert status == 200 and preview["required"]
        assert preview.get("host_call_granted", False) is expected


def test_approvals_speak_the_language_memory_toml_names(tmp_path, monkeypatch):
    """approvals.language: English unless memory.toml says Chinese; nothing else is taken."""
    from agents_memory_ledger import host

    monkeypatch.setattr(host, "language", host.language)  # the service sets it for the process: put it back after
    with pytest.raises(settings.ConfigError):
        settings.load(tmp_path / "other", {"AGENTS_MEMORY_LEDGER__APPROVALS__LANGUAGE": "fr"})
    api = Api(tmp_path, AGENTS_MEMORY_LEDGER__APPROVALS__LANGUAGE="zh")
    try:
        fact = api.add()
        preview = api.preview(action="forget", fact_id=fact, expect=api.seen(fact))
        assert preview["message"].startswith(f"Codex 想永久删除一条记忆（#{fact}）") and UMBRELLA in preview["message"]
    finally:
        api.service.close()


def test_a_document_over_the_api(api, tmp_path):
    """A fact that points to a file an agent wrote: another agent is told where it is, recall shows the path, and
    the session that recalled the fact is told when the file changed. Nothing of the file passes through the API."""
    file = (tmp_path / "lantern-plan.md").resolve()
    file.write_text("Lantern plan. " + "Hang a lantern on the north pier and check its wick. " * 20, encoding="utf-8")
    status, added = api.tool(action="add", content="Lantern project: the plan for hanging the pier lanterns.",
                             title="Lantern plan", origin="said", file=str(file))
    assert status == 200 and added["document"] == {"file": str(file)}, added
    fact, hermes = added["fact_id"], {"agent": "hermes", "instance": "hermes-1"}
    read = api.ask("POST", "/v1/tools/call", {"tool": "fact_store", "args": {"action": "get", "fact_ids": [fact]}},
                   **hermes)[1]["result"]["facts"][0]
    assert read["document"] == {"file": str(file), "bytes": file.stat().st_size} and "north pier" not in json.dumps(read)
    recalled = api.ask("POST", "/v1/recall", {"source": "person", "session_id": "thread-1",
                                              "prompt": "What is the plan for the lantern project?"})[1]
    assert recalled["fact_ids"] == [fact] and f"+document {file}" in recalled["context"], recalled
    file.write_text("Lantern plan, revised.", encoding="utf-8")  # with whatever tool the agent has
    told = api.ask("POST", "/v1/updates", {"session_id": "thread-1"})[1]
    assert told["fact_ids"] == [fact] and f"its document changed ({file})" in told["notice"], told
def test_the_settings_page_edits_the_standing_memory(api):
    """The standing memory over the API the settings page uses: read, replaced by the user's own text, refused when
    it is too long. An agent's next session starts with it. The page has a place for it."""
    import agents_memory_ledger

    assert api.ask("GET", "/v1/standing")[1]["text"] == ""
    status, saved = api.ask("POST", "/v1/standing", {"text": "- Write commit messages in English.\n\nAnswer in Chinese."})
    assert status == 200 and saved["text"] == "Write commit messages in English.\nAnswer in Chinese."
    assert api.ask("GET", "/v1/standing")[1]["used"] == len(saved["text"])
    recalled = api.ask("POST", "/v1/recall", {"source": "person", "session_id": "thread-9", "prompt": ASK})[1]
    assert recalled["context"].startswith("[Standing memory") and "- Answer in Chinese." in recalled["context"]
    status, refused = api.ask("POST", "/v1/standing", {"text": "x" * 2000})
    assert status == 400 and "at most" in refused["message"], refused
    assert api.ask("POST", "/v1/standing", {})[0] == 400
    page = Path(agents_memory_ledger.__file__).with_name("ui.html").read_text(encoding="utf-8")
    assert '"常驻记忆"' in page and "/v1/standing" in page


def test_host_policy_requires_matching_preview_and_live_host_mode(api):
    fact = api.add()
    body = {"tool": "fact_store", "session_id": "audit-session", "args": {
        "action": "forget", "fact_id": fact, "expect": api.seen(fact)}}
    for host in ("codex", "claude-code", "opencode", "antigravity", "dsh", "hermes", "zcode"):
        who = {"agent": host, "instance": host + "-mcp"}
        preview = api.ask("POST", "/v1/approvals/preview", body, **who)[1]
        assert preview.get("ask", True), host
        status, refused = api.ask("POST", "/v1/approvals/execute", {
            "approval_token": preview["approval_token"], "decided_by": "host_policy"}, **who)
        assert status == 409 and refused["code"] == "approval_invalid"
        if host != "zcode":
            assert api.ask("POST", "/v1/sessions/unattended",
                           {"session_id": "audit-session", "unattended": True}, **who)[0] == 400
    who = {"agent": "zcode", "instance": "zcode-mcp"}
    mode = {"session_id": "audit-session", "unattended": True}
    api.ask("POST", "/v1/sessions/unattended", mode, **who)
    token = api.ask("POST", "/v1/approvals/preview", body, **who)[1]["approval_token"]
    api.ask("POST", "/v1/sessions/unattended", {**mode, "unattended": False}, **who)
    api.ask("POST", "/v1/sessions/unattended", mode, **who)
    assert api.ask("POST", "/v1/approvals/execute",
                   {"approval_token": token, "decided_by": "host_policy"}, **who)[0] == 409
    assert api.text(fact) == UMBRELLA


def test_external_sqlite_writer_gets_a_retryable_response_and_leaves_no_partial_write(api):
    import sqlite3

    store = api.service.memory.provider.store
    assert store.read("PRAGMA busy_timeout")[0][0] == 10_000
    store.read("PRAGMA busy_timeout = 50")
    other = sqlite3.connect(store.db_path)
    try:
        other.execute("BEGIN IMMEDIATE")
        status, out = api.tool(action="add", title="Quay bell", content="The quay bell rings at noon.")
        assert status == 503 and out["code"] == "database_busy" and out["retryable"]
        assert other.execute("SELECT COUNT(*) FROM facts").fetchone() == (0,)
    finally:
        other.close()
    assert api.tool(action="add", title="Quay bell", content="The quay bell rings at noon.")[1]["status"] == "added"


def test_service_diagnostics_and_engine_errors_do_not_echo_private_inputs(api, caplog, monkeypatch):
    secret = "synthetic private body with " + TOKEN
    values = api.service.config.values
    values["models"]["embedding"]["command"] = ["python", secret]
    values["engine"]["test_value"] = secret
    api.service.config.warnings.append(secret)
    api.ask("POST", "/v1/sessions/connect", {"capabilities": [secret]}, agent=TOKEN, instance="test")
    report = api.ask("GET", "/v1/diagnostics")[1]
    assert TOKEN not in json.dumps(report)

    def inner(*args):
        raise ValueError(secret)

    provider = api.service.memory.provider
    monkeypatch.setitem(provider._TOOL_HANDLERS, "fact_store", inner)
    status, out = api.tool(action="list")
    assert status == 200 and "error" in out and TOKEN not in json.dumps(out)
    assert "test_service.py:" in caplog.text and " inner" in caplog.text and TOKEN not in caplog.text


def test_near_gives_the_stored_facts_close_to_some_texts(api):
    fact = api.add()
    api.add("The copper telescope is in the cedar cabinet.")
    status, found = api.ask("POST", "/v1/near", {"texts": ["the red umbrella at the gate", "ok"]})
    assert status == 200 and found == {"facts": [
        {"fact_id": fact, "title": title(UMBRELLA), "content": UMBRELLA, "keywords": []}]}
    for wrong in (None, "a text", [""], [3], ["x" * 2001]):
        assert api.ask("POST", "/v1/near", {"texts": wrong})[0] == 400


def test_the_weekly_review_reads_the_facts_and_has_its_list_laid_out(api):
    fact = api.add()
    status, found = api.ask("GET", "/v1/daily/facts")
    assert status == 200 and [one["fact_id"] for one in found["facts"]] == [fact] and found["facts"][0]["title"]
    answer = f"[Ledger list]\nitem: rewrite {fact}\ntext: The red umbrella is in the shed.\nwhy: it moved"
    status, out = api.ask("POST", "/v1/daily/list", {"answer": answer})
    assert status == 200 and out["items"] == 1 and out["page"].endswith(".html") and "it moved" in out["chat"] and "Keywords: none" in out["chat"]
    assert api.ask("POST", "/v1/daily/list", {"answer": 3})[0] == 400
    status, found = api.ask("POST", "/v1/recall", {"source": "person", "prompt": "store 1", "session_id": "another"})
    assert status == 200 and '"action": "picked"' in found["context"] and found["context"].startswith("<memory-context>")
    status, asked = api.ask("POST", "/v1/approvals/preview", {"tool": "fact_store", "args": {"action": "picked", "query": "store 1"}})
    assert status == 200 and "The red umbrella is in the shed." in asked["message"] and "1 in all" in asked["message"]
    status, done = api.ask("POST", "/v1/approvals/execute", {"approval_token": asked["approval_token"]})
    assert status == 200 and done["result"]["done"] == [1] and api.text(fact) == "The red umbrella is in the shed."
