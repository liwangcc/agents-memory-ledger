"""The agent's last reply beside a message that leans on it (engine/semantic/said_before.py), without a model."""
import io
import json
import time
import urllib.error
from types import SimpleNamespace

import numpy as np
import pytest

from agents_memory_ledger import config as settings
from agents_memory_ledger import sidecar, turn_recall
from agents_memory_ledger.core import nothing
from agents_memory_ledger.engine.semantic import said_before
from agents_memory_ledger.service import Service
from test_sidecar_judge import server  # noqa: F401  the fixture

KNOWN = dict(zip(("judge_profile", "judge_adapter_sha256"), next(iter(said_before.CUT))))
REPLY = "Two places could hold it: the attic, or the cedar box in the hall. Which one should I check first?"


def add(rows, shown=(), identity=KNOWN, fits=lambda s, f, strict: True, known=lambda i: {"fact_id": i}):
    provider = SimpleNamespace(_sem_total_cap=7, _min_coverage=.3, _retriever=SimpleNamespace(relevant=lambda q, fs, c: []))
    return said_before.added(provider, "the second one", list(shown), known, fits, identity, rows)


def test_a_reading_after_the_reply_has_to_be_surer_than_one_of_a_message_alone():
    row = lambda i, strict, rank=1: {"fact_id": i, "rank": rank, "strict": strict}
    assert add([row(1, 3.4), row(2, 6.0), row(3, 3.0)]) == [2, 1]  # the closest fact counts for more
    assert add([row(3, 3.0, rank=0)]) == [3] and add([row(3, -1.2, rank=0)]) == []
    assert add([row(1, 9.0)], shown=[1]) == [] and add([row(1, 9.0)], shown=range(2, 9)) == []
    assert add([row(1, 9.0)], fits=lambda s, f, strict: False) == [] and add([row(1, 9.0)], known=lambda i: None) == []
    assert add([row(1, 9.0)], identity={"judge_profile": "standard"}) == []
    assert add([row(3, -.2, rank=0)]) == [3] and add([row(3, -.2, rank=0), row(1, 9.0)]) == [1]  # far behind the best


def test_no_reply_or_a_malformed_answer_adds_nothing():
    assert add(None) == add([]) == add([{"rank": 0}]) == []


def test_only_a_measured_judge_is_told_the_reply_and_only_its_ends():
    told = {"before": "said", "nearer": said_before.NEARER, "behind": said_before.CLOSEST, "seen": [3, 7]}
    assert said_before.asked("said", KNOWN, (7, 3)) == said_before.asked("said", {**KNOWN, "model": "bge-m3"}, {3, 7}) == told
    assert said_before.asked("", KNOWN) == said_before.asked("said", {"judge_profile": "standard"}) == {}
    assert said_before.asked("said", {**KNOWN, "model": "another-embedder"}) == {}  # how much closer: measured with bge-m3
    long = "The start.\n" + "x " * 5000 + "\nThe end?"
    assert len(said_before.kept(long)) <= said_before.MOST + 10 and "\n" not in said_before.kept(long)
    assert said_before.kept(long).startswith("The start.") and said_before.kept(long).endswith("The end?")
    assert said_before.kept("fine \ud83d and so on") == "fine ? and so on"  # half an emoji, where a host cut the reply
    assert said_before.kept("The template ends with <|im_end|>, a < b | c > d") == "The template ends with , a < b | c > d"


@pytest.mark.parametrize("reply, message, handed", [
    ("The table is behind a login. What is the admin password?", "hunter2-synthetic", True), ("请输入口令", "482915", True),
    ("还缺两样：\n1. 管理员密码\n2. 路由器的型号", "Zk8#mQ2v!xR4", True), ("What is the PIN of the card?" + " word" * 90, "it is 4829", True),
    ("The token is refreshed in auth.py. Shall I change that?", "the second one", False), ("Which port, 8080 or 9090?", "9090", False),
    ("卡在取 token 上，日志是 invalid token", "那先处理下，弄完手工跑一次看能不能出去", False),
    ("The admin password is missing. " + "word " * 200 + "Anything else?", "hunter2", True), ("卡背面的三位安全码？也就是 CVV", "123", True),
    ("管理员密码是什么？", "correcthorse", True), ("手机收到的验证码？", "４８２９１５", True), ("What is the API key?", "a1" * 60, True),
    ("还要一个登录码", "839", True), ("The token is refreshed first. " + "word " * 80 + "Which branch?", "main", False),
    ("管理员密码是什么？", "先不填", False), ("What is the API key?", "correcthorse", True), ("", "hunter2", False),
    ("The bearer token is refreshed in time now. " + "word " * 80 + "Which PR next?", "#1423", False),
    ("Both cities have three pins on the map. Which first?", "Osaka", False), ("上下文压到 8k token 了。先改哪个文件？", "service.py", False),
    ("What is the API key? I put it into the .env file myself.", "a1b2c3", True), ("把 API key 发我。", "a1b2c3", True),
    ("What API key does deploy.sh use?", "a1b2c3d4e5", True), ("What is the API key? And which region?", "correcthorse", True),
    ("请把 GitHub token 发给我。拿到以后我就继续部署。", "a1b2c3d4e5", True), ("要不要我来配？把密钥发我就行。", "a1b2c3d4e5", True),
    ("The key goes into settings?tab=keys now. Which page next?", "config.py", False), ("短信校验码是多少？", "482915", True),
    ("I can't go on without the admin password.", "correcthorse", True), ("要接着做，得先有数据库密码。\n", "correcthorse", True),
    ("我倾向第二种，也不用改现有的 API key 校验。", "第二种，分区数用 128", False), ("Both work. The second one keeps the bearer token out of the logs.", "second", False),
    ("这个版本已经发布，token 校验在开发分支上。", "commit", False), ("The token counter moved to utils.py. We don't need the old type any more.", "deploy", False),
    ("- The token counter moved to utils.py\n- The tests pass\nWhich file next?", "schema.sql", False),
    ("还缺 API key。", "3f9a1c7e5b2d4806" * 2, True), ("This step requires an access token.", "Zk8mQ2vxT5bN1cRwJ7hP3dLs", True), ("No token there.", "src/auth/token_v2.py", False),
    ("Next I'd want the API key.", "a1b2c3d4e5", True), ("Could I have the token.", "correcthorse", True),
    ("What is the seed phrase? I wait here.", "a1b2c3d4e5", True), ("What is the client secret?", "correcthorse", True),
])
def test_a_reply_that_names_a_credential_is_not_read_with_what_may_be_one(reply, message, handed):
    assert said_before.hands_over(message, reply) is handed
    assert said_before.hands_over(message, "", said_before.wants(reply)) is handed  # the reply itself was not kept


def test_a_message_of_one_very_long_word_is_seen_through_in_no_time():
    started = time.monotonic()
    for message in ("a/b" * 200_000, "-" * 600_000, "x" * 600_000 + "=1", '{"a":' * 100_000):
        said_before.hands_over(message, "Which password file do I read?"), said_before.hands_over(message, "")
        said_before.hands_over("hunter2", message), said_before.hands_over("\ufdfa" * 500_000, "The password?")
    assert time.monotonic() - started < 10  # a pattern that goes back over the word takes minutes; a slow machine under load took 3.5


def test_a_thank_you_or_a_mere_sign_leans_on_nothing():
    assert not any(map(said_before.leans, ("谢谢", "Thanks, that's all for now", "？", "...", "👍", "")))
    assert all(map(said_before.leans, ("第二个吧", "2", "行", "src/app.py", "the second one then")))


def test_the_sidecar_reads_after_the_reply_only_what_the_reply_brings_closer(server, monkeypatch):  # noqa: F811
    facts = [{"fact_id": n, "content": f"Synthetic fact {n}.", "tags": "", "trust_score": .1 if n == 4 else .5} for n in range(6)]
    given = []
    monkeypatch.setattr(server, "read_facts", lambda: facts)
    monkeypatch.setattr(server, "current_vector", lambda f: np.eye(6, dtype=np.float32)[f["fact_id"]])
    monkeypatch.setattr(server, "_judge_whole", lambda texts, alike=None: given.append((texts, alike)) or [float(n) for n in range(len(texts))])
    close = {"the second one": [.5, .4, .3, .2, .9, .1], "the reply\nthe second one": [.5, .47, .5, .6, .99, .1], "the reply": [1, 0, 0, 0, 0, 0]}
    server.STATE.update(model=SimpleNamespace(encode=lambda texts, **_k: np.array([close[t] for t in texts], dtype=np.float32)), device="cuda",
                        judge=(None, None, 0, 0, "cuda"))
    rows, total, beside = server.judge_message("the second one", [], 2, .3, before="the reply", nearer=.08, behind=3)
    near, after = beside["pieces"], beside["after"]
    assert ([r["fact_id"] for r in rows], total, near) == ([0, 1], 6, [])
    assert [(r["fact_id"], r["rank"], r["strict"]) for r in after] == [(3, 0, 2.0), (2, 2, 3.0)]  # 1 comes .07 closer, 4 is not trusted
    assert beside["near"] == .5  # the message and the reply
    (texts, alike), = given
    assert alike == [2, 2] and all("the reply\nthe second one" in t for t in texts[2:]) and "the reply" not in texts[0]
    *_, beside = server.judge_message("the second one", [2], 2, .3, before="the reply", nearer=.08, behind=2)
    assert [r["fact_id"] for r in beside["after"]] == [3]  # the two closest are 3 and 0, and the reply brings 0 no closer
    *_, beside = server.judge_message("the second one", [], 2, .3, before="the reply", nearer=.08, behind=2, seen={3, 0})
    assert [(r["fact_id"], r["rank"]) for r in beside["after"]] == [(2, 2)]  # what the session knows takes no place


@pytest.mark.parametrize("message, source, reply, told", [
    ("the second one, please", "person", REPLY, True), ("that one", "person", REPLY, True),  # too short to be looked up alone
    ("the second one, please", "person", "", False), ("the second one, please", "explicit", REPLY, False),
    ("the second one, please", "person", REPLY + " Authorization: Bearer synthetic1234567", False),
])
def test_a_person_s_message_is_looked_up_after_the_reply_it_answers(memory, monkeypatch, message, source, reply, told):
    provider, sent = memory.provider, []
    fact = provider.store.read("SELECT fact_id FROM facts WHERE content LIKE '%telescope%'")[0]["fact_id"]

    def transport(route, body, timeout):
        sent.append((route, body))
        if route == "/health":
            return {"ok": True, "judge": True, "device": "cuda", "store_id": "s", **KNOWN}
        if route == "/sync":
            return {"remaining": 0}
        after = [{"fact_id": fact, "rank": 0, "strict": 5.0}] if body.get("before") else []
        return {"facts": [{"fact_id": i, "cos": .1, "rank": 3, "strict": -9.0} for i in body["ids"]], "after": after, **KNOWN}

    monkeypatch.setattr(provider, "transport", transport)
    monkeypatch.setattr(memory, "_ask", transport)
    monkeypatch.setattr(provider, "_judge", True)
    monkeypatch.setattr(provider, "_sem_enabled", True)
    found = memory.recall(message, agent="test", session_id="s", source=source, before=reply)
    asked = [body for route, body in sent if route == "/judge"]
    assert found["fact_ids"] == ([fact] if told else [])
    assert [body.get("before") for body in asked] == ([said_before.kept(reply)] if told else [None])


def test_the_reply_takes_nothing_from_what_the_message_finds_alone(memory, monkeypatch):
    """Two sentences in a row are held to more beside another fact (pieces.BESIDE), and the list has an end."""
    provider, sent = memory.provider, []
    umbrella, telescope, meeting = memory.ids

    def transport(route, body, timeout):
        if route == "/health":
            return {"ok": True, "judge": True, "device": "cpu", "store_id": "s", **KNOWN}
        if route == "/sync":
            return {"remaining": 0}
        sent.append(body)
        after = [{"fact_id": f, "rank": n, "strict": 6.0} for n, f in enumerate((telescope, meeting)) if f not in body.get("seen", ())]
        return {"facts": [], "pieces": [], "joined": [{"query": 0, "fact_id": umbrella, "rank": 0, "strict": 1.2}],
                "after": after if body.get("before") else [], **KNOWN}

    monkeypatch.setattr(provider, "transport", transport)
    monkeypatch.setattr(memory, "_ask", transport)
    monkeypatch.setattr(provider, "_judge", True)
    monkeypatch.setattr(provider, "_sem_enabled", True)
    monkeypatch.setattr(provider._retriever, "names_fit", lambda text, f: True)
    message = "I walked in from the rain an hour ago. Where would I hang it to dry? The floor is wet already."
    alone = memory.recall(message, agent="test", session_id="alone", source="person")["fact_ids"]
    both = memory.recall(message, agent="test", session_id="s", source="person", before=REPLY)["fact_ids"]
    assert alone == [umbrella] and both == [umbrella, telescope, meeting]
    memory.recall("the second one, please", agent="test", session_id="s", source="person", before=REPLY)
    assert set(sent[-1]["seen"]) == {umbrella, telescope, meeting}  # told a turn ago: not to be read again


def test_a_failure_after_the_reply_leaves_what_the_message_brings_alone(server, monkeypatch):  # noqa: F811
    read = lambda *a: ([{"fact_id": 1, "cos": .5, "rank": 0, "strict": 4.0}], 6, {"pieces": [{"query": 0, "fact_id": 2, "rank": 0, "strict": 3.0}]})

    def failing(*a):
        if len(a) > 9:
            raise RuntimeError("after the reply")
        return read(*a)

    monkeypatch.setattr(server, "judge_message", failing)
    server.STATE.update(judge=(None, None, 0, 0, "cuda"), judge_adapter_sha256="x")
    body = {"query": "the second one", "ids": [], "k": 2, "pieces": ["the second one"], "pairs": 5, "before": "the reply", "nearer": .08, "behind": 2}
    out, data = {}, json.dumps(body).encode()
    request = SimpleNamespace(headers={"Content-Length": str(len(data))}, rfile=io.BytesIO(data), path="/judge",
                              _send=lambda status, answer: out.update(answer, status=status))
    server.STATE["ready"] = True
    server.Handler.do_POST(request)
    assert out["status"] == 200 and out["facts"] and out["pieces"] and "after" not in out


@pytest.fixture
def judged(memory, monkeypatch):
    """The memory before a measured judge. sent: what the sidecar was asked; facts, after: what it answers; fails, probe:
    raised instead, probe for its health; meanwhile: called while it reads."""
    provider, held = memory.provider, SimpleNamespace(memory=memory, provider=memory.provider, sent=[], facts=[], pieces=[], after=[],
                                                      fails=None, probe=None, meanwhile=lambda: None, more={})

    def transport(route, body, timeout):
        held.sent.append((route, body))
        if route == "/health":
            if held.probe:
                raise held.probe
            return {"ok": True, "judge": True, "device": "cuda", "store_id": "s", **KNOWN}
        if route == "/sync":
            return {"remaining": 0}
        held.meanwhile()
        if held.fails:
            raise held.fails
        return {"facts": [{"fact_id": i, "cos": .1, "rank": 3, "strict": -9.0} for i in body["ids"]] + held.facts,
                "pieces": held.pieces, "after": held.after if body.get("before") else [], **held.more, **KNOWN}

    monkeypatch.setattr(provider, "transport", transport)
    monkeypatch.setattr(memory, "_ask", transport)
    monkeypatch.setattr(provider, "_judge", True)
    monkeypatch.setattr(provider, "_sem_enabled", True)
    held.ask = lambda message, before=REPLY, source="person", **k: memory.recall(message, agent="t", session_id="s", source=source, before=before, **k)
    held.told = lambda: [body.get("before") for route, body in held.sent if route == "/judge"]
    return held


def test_a_judge_left_alone_is_asked_nothing_for_the_replys_sake(judged):
    """Not its health either: asked in the middle of a turn, that gave the engine to another session, and both waited for good."""
    judged.provider._judge_paused, judged.provider._judge_health_until = time.monotonic() + 60, 0.0
    found = judged.ask("that one")
    assert judged.sent == [] and not found["degraded"] and found["stages"]["judge"] == "skipped"
    assert judged.ask("the second one, please")["degraded_reason"] == "judge_paused"  # worth a lookup by itself: told as ever


def test_nobody_is_told_of_a_failure_where_the_reply_alone_was_worth_a_lookup(judged):
    judged.fails = TimeoutError()
    found = judged.ask("that one")
    assert judged.told() == [said_before.kept(REPLY)] and not found["degraded"] and not found["fact_ids"]
    assert judged.provider._judge_paused == 0.0  # nor does it keep the judge from anybody else's message
    assert judged.ask("the second one, please")["degraded_reason"] == "timeout"
    assert judged.told()[1:] == [None]  # nor is it read again before the judge has shown that it has the time


@pytest.mark.parametrize("fails", [ConnectionRefusedError(), ConnectionResetError(),
                                   urllib.error.HTTPError("/judge", 503, "", {}, None), urllib.error.HTTPError("/judge", 404, "", {}, None)])
def test_what_the_reply_alone_sent_leaves_no_failure_for_the_next_message(judged, fails):
    """Neither its failed request nor its failed probe of the sidecar's health: the next message asks for itself."""
    umbrella = judged.memory.ids[0]
    judged.fails = fails
    assert not judged.ask("that one")["degraded"]
    judged.fails, judged.facts = None, [{"fact_id": umbrella, "cos": .9, "rank": 0, "strict": 9.0}]
    assert judged.ask("where does the second one stand now")["fact_ids"] == [umbrella]
    judged.provider._judge_health_until, judged.provider._judge_slow, judged.probe = 0.0, 0.0, TimeoutError()
    routes = len(judged.sent)
    assert not judged.ask("that one")["degraded"] and [route for route, _ in judged.sent[routes:]] == ["/health"]  # once
    judged.probe = None
    assert judged.ask("when does the group meet each week")["stages"]["judge"] == "ran"


def test_a_message_that_comes_while_another_is_read_is_read_after_its_reply_too(judged):
    inside = []
    judged.meanwhile = lambda: inside.append(judged.provider._judge_slow <= time.monotonic())
    judged.ask("the second one, please")
    assert inside == [True]


def test_a_judge_that_took_over_half_its_time_is_spared_the_reply_once(judged):
    judged.provider._judge_slow = time.monotonic() + 60
    judged.ask("the second one, please"), judged.ask("and the third one, please")
    assert judged.told() == [None, said_before.kept(REPLY)]
    judged.provider._judge_slow = time.monotonic() - 1  # nor does it stay so for messages that nothing but the reply sends it
    judged.ask("that one")
    assert judged.told()[2:] == [said_before.kept(REPLY)]


def test_what_a_search_or_a_late_recall_told_is_not_read_again(judged):
    umbrella, telescope, meeting = judged.memory.ids
    judged.facts = [{"fact_id": telescope, "cos": .9, "rank": 0, "strict": 9.0}]
    judged.ask("where does the second one stand now", before="")
    judged.facts = [{"fact_id": meeting, "cos": .9, "rank": 0, "strict": 9.0}]
    assert judged.ask("when does the group meet each week", before="", source="explicit")["fact_ids"] == [meeting]
    judged.facts = []
    judged.ask("the second one, please")
    assert set(judged.sent[-1][1]["seen"]) == {telescope, meeting}
    judged.memory.call("fact_store", {"action": "get", "fact_ids": [umbrella]}, agent="t", session_id="s")
    judged.facts = [{"fact_id": meeting, "cos": .9, "rank": 0, "strict": 9.0}]
    judged.ask("the second one, please", late=True)  # what the agent read by itself meanwhile stays known
    assert umbrella in judged.memory._recalled["t:s"]


def test_a_fact_is_not_read_again_for_as_long_as_it_would_not_be_given_again(judged):
    telescope, given = judged.memory.ids[1], []
    judged.facts = [{"fact_id": telescope, "cos": .9, "rank": 0, "strict": 9.0}]
    for turn in range(16):
        found = judged.ask(f"where does the second one stand now, part {turn}")
        given.append(telescope in found["fact_ids"])
        assert (telescope in judged.sent[-1][1]["seen"]) is not given[-1]
    assert given[0] and 1 < sum(given) < 5


def test_a_late_recall_out_of_time_is_tried_again_without_the_reply(tmp_path, monkeypatch):
    service, seen = Service(settings.load(tmp_path / "data", {}), "t"), []
    answers = ["starting", "timeout", ""]

    def recall(prompt, **k):
        seen.append(k["before"])
        reason = answers.pop(0)
        return {**nothing(), "degraded_reason": reason, "stages": {**nothing()["stages"], "judge": "failed" if reason else "ran"}}

    monkeypatch.setattr(service.memory, "recall", recall)
    headers = {"X-Agent-Id": "codex", "X-Agent-Instance": "i", "Authorization": "Bearer t"}
    ask = lambda path, **body: service.handle("POST", path, headers, json.dumps({"session_id": "s", **body}).encode())
    ask("/v1/recall", prompt="the second one, please", before=REPLY)
    ask("/v1/updates"), ask("/v1/updates")
    assert seen == [REPLY, REPLY, ""] and turn_recall.WAITS[1] == "timeout"
    service.close()


@pytest.mark.parametrize("folder, called", [("models/bge-m3", "bge-m3"), ("hub/models--BAAI--bge-m3/snapshots/5617a9f6", "bge-m3"),
                                            ("models/another-embedder", "another-embedder"), ("models/BAAI_bge-m3", "bge-m3"),
                                            ("bge-m3-and-others/gte-large", "gte-large"), ("models/bge-m3-distilled", "bge-m3-distilled")])
def test_the_sidecar_says_which_embedder_it_was_started_with(tmp_path, monkeypatch, folder, called):
    monkeypatch.setenv("SEMANTIC_MODEL_ID", "bge-m3")  # another store's
    config = settings.load(tmp_path, {})
    config.values["models"]["embedding"].update(mode="local", model=str(tmp_path / folder), command=["python", "{server}"])
    monkeypatch.setattr(sidecar, "health", lambda *a, **kw: None)
    monkeypatch.setattr(sidecar.subprocess, "Popen", lambda *a, **kw: SimpleNamespace(pid=1, env=kw["env"]))
    assert sidecar.start(config).env["SEMANTIC_MODEL_ID"] == called


@pytest.mark.parametrize("own,given", [(None, True), ((.50, -2.0), False), ((.05, -2.0), True)])  # as main has it; a second look takes it back; sure enough for none
def test_a_judge_may_have_its_own_limit_for_the_second_look(judged, monkeypatch, own, given):
    umbrella, telescope, meeting = judged.memory.ids
    weak, sure, asked = {"fact_id": telescope, "cos": .6, "rank": 0, "strict": -3.0}, {"fact_id": meeting, "cos": .5, "rank": 1, "strict": 4.5}, judged.provider.transport
    if own is not None:
        monkeypatch.setitem(said_before.AGAIN, tuple(KNOWN.values()), own)
    judged.provider.transport = lambda route, body, timeout: ({"facts": [{"fact_id": i, "strict": -3.0} for i in body["ids"]]}
                                                              if body and body.get("scores_only") else asked(route, body, timeout))
    judged.provider._two_hop, judged.facts, judged.more, judged.provider._retriever.names_fit = False, [weak, sure], {"near": .62}, lambda text, f: True
    got = judged.memory.recall("the second one, please", agent="t", session_id="own", source="person", before=REPLY)["fact_ids"]
    assert got == ([meeting, telescope] if given else [meeting])


def test_what_was_weakly_read_is_looked_at_again_behind_the_reply(judged, monkeypatch):
    """The closest fact to a short message is given on little; read after the reply, most of those are beside the point."""
    umbrella, telescope, meeting = judged.memory.ids
    weak, sure = {"fact_id": telescope, "cos": .6, "rank": 0, "strict": -3.0}, {"fact_id": meeting, "cos": .5, "rank": 1, "strict": 4.5}
    look, asked = {"strict": said_before.LOW - 1}, judged.provider.transport

    def transport(route, body, timeout):
        if not body or not body.get("scores_only"):
            return asked(route, body, timeout)
        looks.append(body), limits.append(timeout)
        if "fails" in look:
            raise look["fails"]
        return {"facts": [{"fact_id": i, "strict": look["strict"]} for i in body["ids"]]}

    looks, limits, judged.provider._two_hop = [], [], False
    monkeypatch.setattr(judged.provider, "_sem_timeout", 5.5)
    judged.provider.transport, judged.facts, judged.more = transport, [weak, sure], {"near": .62}
    judged.provider._retriever.names_fit = lambda text, f: True
    ask = lambda session, before=REPLY: judged.memory.recall("the second one, please", agent="t", session_id=session, source="person", before=before)["fact_ids"]
    assert ask("low") == [meeting] and [b["ids"] for b in looks] == [[telescope]]  # the sure one is not read again
    assert looks[0]["query"] == f"{said_before.kept(REPLY)}\nthe second one, please"
    look["strict"] = said_before.LOW
    assert ask("not so low") == [meeting, telescope]
    look["fails"] = TimeoutError()
    assert ask("no answer") == ask("nor is another asked for soon") == [meeting, telescope] and len(looks) == 3
    assert max(limits) <= 1.5  # what the message found alone does not wait longer for it
    judged.provider._no_second_look = 0.0
    assert ask("no reply", before="") == [meeting, telescope] and len(looks) == 3
    for judged.more in ({}, {"near": .42}):  # an older sidecar, and a message that has nothing to do with the reply
        assert ask(f"near {judged.more}") == [meeting, telescope] and len(looks) == 3
    judged.more = {"near": .62}
    judged.facts, judged.pieces = [weak, sure], [{"query": 0, "fact_id": telescope, "rank": 0, "strict": 5.0}]
    look["strict"] = said_before.LOW - 1
    del look["fails"]
    long = "I looked in the attic again. Where did the second one go, please?"
    assert judged.memory.recall(long, agent="t", session_id="sentence", source="person", before=REPLY)["fact_ids"] == [meeting, telescope]
    assert len(looks) == 3  # a sentence of the message is sure of it
    judged.facts, judged.pieces = [sure], []
    assert ask("nothing weak") == [meeting] and len(looks) == 3
    judged.facts, quick = [weak, sure], judged.provider.transport
    judged.provider.transport = lambda route, *a: (time.sleep(.32 if route == "/judge" else 0), quick(route, *a))[1]
    monkeypatch.setattr("agents_memory_ledger.engine.semantic._JUDGE_TIMEOUT", .6), monkeypatch.setattr(judged.provider, "_sem_timeout", .6)
    assert ask("slow") == [meeting, telescope] and len(looks) == 3  # over half its time gone: no more is asked of it


def test_what_a_fact_taken_back_led_to_goes_with_it(judged, monkeypatch):
    umbrella, telescope, meeting = judged.memory.ids
    judged.facts, judged.more = [{"fact_id": telescope, "cos": .6, "rank": 0, "strict": -3.0}], {"near": .62}
    judged.provider._retriever.names_fit = lambda text, f: True
    monkeypatch.setattr(judged.provider, "_two_hop_expand", lambda query, key, turn, shown, *a: [umbrella] if shown == [telescope] else [])
    monkeypatch.setattr(judged.provider, "_two_hop", True)
    asked, logit = judged.provider.transport, [said_before.LOW - 1]
    judged.provider.transport = lambda route, body, timeout: (
        {"facts": [{"fact_id": i, "strict": logit[0]} for i in body["ids"]]} if body and body.get("scores_only") else asked(route, body, timeout))
    ask = lambda session, message="the second one, please", before=REPLY: judged.memory.recall(
        message, agent="t", session_id=session, source="person", before=before)["fact_ids"]
    assert ask("low") == []
    judged.pieces = [{"query": 0, "fact_id": umbrella, "rank": 0, "strict": 5.0}]  # but for what a sentence finds by itself
    assert ask("a sentence", "I looked in the attic again. Where did the second one go, please?") == [umbrella]
    judged.pieces = []
    logit[0] = 0.0
    assert ask("upheld") == [telescope, umbrella]


@pytest.mark.parametrize("bar, strict, more, given", [
    (None, -.9, {}, False), (-1.0, -.9, {}, True), (-1.0, -1.1, {}, False),  # a judge without such a bar; over it; under it
    (-1.0, -.9, {"trust": 0}, False), (-1.0, -.9, {"source": "explicit"}, False), (-1.0, -.9, {"better": -.5}, False)])  # never recalled; a search; another is the best
def test_what_reads_best_of_all_is_given_on_less(judged, monkeypatch, bar, strict, more, given):
    umbrella, telescope, meeting = judged.memory.ids
    from agents_memory_ledger.engine.semantic import judged_recall
    if bar is not None:
        monkeypatch.setitem(judged_recall.BEST, tuple(KNOWN.values()), bar)
    judged.provider._two_hop, judged.provider._retriever.names_fit = False, lambda text, f: False  # it lacks the message's names: the judge read them
    judged.facts = [{"fact_id": telescope, "cos": .5, "rank": 4, "strict": strict}] + [{"fact_id": meeting, "cos": .4, "rank": 5, "strict": more["better"]} for _ in [0] if "better" in more]
    if "trust" in more:
        monkeypatch.setattr(judged.provider, "_recallable", lambda f: False)
    got = judged.ask("Where does the instrument that Peter borrowed live now, after it went back?", before="", source=more.get("source", "person"))["fact_ids"]
    assert (telescope in got) is given and (meeting in got) is ("better" in more)
    if given:  # nor again a turn later, nor the next best in its place
        judged.facts.append({"fact_id": meeting, "cos": .4, "rank": 5, "strict": strict - .05})
        assert judged.ask("Where does the instrument that Peter borrowed live now, after it went back?", before="")["fact_ids"] == []


def test_what_reads_best_stays_out_where_a_second_look_took_it_back(judged, monkeypatch):
    umbrella, telescope, meeting = judged.memory.ids
    from agents_memory_ledger.engine.semantic import judged_recall
    monkeypatch.setitem(judged_recall.BEST, tuple(KNOWN.values()), -4.0)
    asked = judged.provider.transport
    judged.provider.transport = lambda route, body, timeout: ({"facts": [{"fact_id": i, "strict": -6.0} for i in body["ids"]]}
                                                              if body and body.get("scores_only") else asked(route, body, timeout))
    judged.provider._two_hop, judged.facts, judged.more, judged.provider._retriever.names_fit = False, [{"fact_id": telescope, "cos": .6, "rank": 0, "strict": -3.0}], {"near": .62}, lambda text, f: True
    assert judged.memory.recall("the second one, please", agent="t", session_id="back", source="person", before=REPLY)["fact_ids"] == []


@pytest.mark.parametrize("odd", [[None], 7, [{"strict": 5.0}], [{"fact_id": 1, "strict": "high"}]])
def test_odd_rows_have_no_best(monkeypatch, odd):
    from agents_memory_ledger.engine.semantic import judged_recall
    monkeypatch.setitem(judged_recall.BEST, tuple(KNOWN.values()), -1.0)
    assert judged_recall.best(KNOWN, odd) is None
    assert judged_recall.best(KNOWN, None, [], [{"fact_id": 1}, {"fact_id": 2, "strict": 0.5}], [{"fact_id": 3, "strict": .7}]) == 3


@pytest.mark.parametrize("odd", [[{"query": 9, "fact_id": 2, "rank": 0, "strict": 5.0}], [{"fact_id": 2, "strict": 5.0}], [{"query": 0, "fact_id": 2}], [None], 7])
def test_sentences_oddly_answered_cost_no_more_than_themselves(judged, odd):
    telescope = judged.memory.ids[1]
    judged.facts, judged.pieces, judged.more = [{"fact_id": telescope, "cos": .6, "rank": 0, "strict": -3.0}], odd, {"near": .62}
    judged.provider._retriever.names_fit = lambda text, f: True
    for before in ("", REPLY):
        found = judged.memory.recall("I looked in the attic again. Where did the second one go, please?", agent="t", session_id=before[:9] or "none", source="person", before=before)
        assert found["fact_ids"] == [telescope] and not found["degraded"]

