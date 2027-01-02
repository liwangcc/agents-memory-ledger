"""What the agent does first, looked up with its turn's message (engine/semantic/acting.py), without a model."""
import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from agents_memory_ledger import client, core, turn_recall
from agents_memory_ledger import config as settings
from agents_memory_ledger.adapters import codex_hook
from agents_memory_ledger.engine.semantic import acting
from agents_memory_ledger.service import Service
from test_said_before import KNOWN, judged  # noqa: F401  the fixture
from test_sidecar_judge import server  # noqa: F401  the fixture

ACT = "write_file: db/0042_due.sql\nCREATE TABLE due_reminder (id bigserial)"


@pytest.fixture
def acts(judged):  # noqa: F811
    """Asked while the agent acts: what the sidecar then answers is held.after, and the second request on each message is the act's."""
    judged.provider._retriever.names_fit = lambda text, f: True
    judged.act = lambda act=ACT, session="s", **k: judged.memory.while_acting(act, agent="t", session_id=session, **{"changes": act == ACT, **k})
    judged.brings = lambda *facts: setattr(judged, "after", [{"fact_id": f, "cos": .5, "rank": n, "strict": s} for n, (f, s) in enumerate(facts)])
    judged.asked_for = lambda: [body for route, body in judged.sent if route == "/judge" and body.get("behind") == acting.CLOSEST and not body["ids"] and body["query"] != "add that table too"]
    return judged


def test_what_the_agent_does_brings_what_its_message_did_not(acts):
    umbrella, telescope, meeting = acts.memory.ids
    acts.ask("add that table too", before="")
    acts.brings((telescope, 2.0), (umbrella, acting.BAR[tuple(KNOWN.values())] - .1))
    found = acts.act()
    asked, = acts.asked_for()
    assert found["fact_ids"] == [telescope] and f"#{telescope}" in found["context"] and "<memory-context>" in found["context"]
    assert (asked["before"], asked["query"], asked["ids"], asked["k"]) == ("add that table too", ACT, [], 0)
    acts.brings((telescope, 9.0), (meeting, 3.0))
    assert acts.act("Bash: psql -f db/0042_due.sql")["fact_ids"] == [meeting]  # not twice in a turn
    assert acts.asked_for()[1]["seen"] == [telescope]
    acts.facts = [{"fact_id": telescope, "cos": .9, "rank": 0, "strict": 9.0}]
    assert acts.ask("where does the second one stand now", before="")["fact_ids"] == []  # nor in the turns after it
    assert telescope in acts.asked_for()[-1]["seen"]


def test_a_turn_has_so_many_lookups_and_facts(acts):
    umbrella, telescope, meeting = acts.memory.ids
    acts.ask("add that table too", before="")
    assert [acts.act(f"Bash: step {n}")["count"] for n in range(acting.ACTS + 2)] == [0] * (acting.ACTS + 2)
    assert len(acts.asked_for()) == acting.ACTS
    assert [acts.act(f"apply_patch: step {n}", changes=True)["count"] for n in range(acting.ACTS + 2)] == [0] * (acting.ACTS + 2)
    assert len(acts.asked_for()) == 2 * acting.ACTS  # what changes files is looked up after any look around
    acts.sent.clear()
    acts.ask("and the view on it, please", before="")
    acts.act("Bash: ls"), acts.act("Bash: ls")
    assert len(acts.asked_for()) == 1  # the same again asks nothing new
    acts.brings((umbrella, 5.0), (telescope, 4.0), (meeting, 3.0))
    assert acts.act()["fact_ids"] == [umbrella, telescope] and acting.MOST == 2
    asked = len(acts.asked_for())
    assert acts.act("Bash: something else")["fact_ids"] == [] and len(acts.asked_for()) == asked


@pytest.fixture
def later(acts):
    """As acts, from a host that puts nothing beside a tool's result, and asks before the next model call (Antigravity)."""
    acts.tell = lambda act=ACT, wrote=(): acts.memory.act_later(act, agent="t", session_id="s", wrote=wrote)
    acts.next_call = lambda: (acts.memory.updates(agent="t", session_id="s"), acts.memory.acted(agent="t", session_id="s"))[1]
    acts.given = lambda: {fact for fact, _, _ in acts.memory._sessions.repeats.get("t:s") or ()} | {*acts.memory._recalled.get("t:s", ())}
    return acts


def test_what_is_found_waits_for_the_next_model_call_and_counts_as_given_only_then(later, monkeypatch):
    umbrella, telescope, meeting = later.memory.ids
    later.ask("add that table too", before="")
    later.brings((telescope, 2.0))
    reading, go = threading.Event(), threading.Event()
    later.meanwhile = lambda: (reading.set(), go.wait(10))
    monkeypatch.setattr(core, "_ACT_WAIT", .1)
    started = time.monotonic()
    later.tell()
    assert time.monotonic() - started < 1 and reading.wait(10)
    assert later.next_call()["count"] == 0  # not read yet, and the call is not held up for ever
    go.set()
    monkeypatch.setattr(core, "_ACT_WAIT", 10)
    later.memory.acting.settled("t:s", 10)
    assert telescope not in later.given()
    found = later.next_call()
    assert found["fact_ids"] == [telescope] and "<memory-context>" in found["context"] and telescope in later.given()
    assert later.next_call()["count"] == 0  # once
    later.brings((telescope, 9.0), (meeting, 3.0))
    later.tell("run_command: psql -f db/0042_due.sql")
    assert later.next_call()["fact_ids"] == [meeting] and telescope in later.asked_for()[-1]["seen"]


def test_tools_that_end_at_once_share_what_the_turn_has(later):
    umbrella, telescope, meeting = later.memory.ids
    later.ask("add that table too", before="")
    later.brings((umbrella, 5.0), (telescope, 4.0), (meeting, 3.0))
    for n in range(acting.ACTS + 2):
        later.tell(f"run_command: step {n}")
    assert later.next_call()["fact_ids"] == [umbrella, telescope] and len(later.asked_for()) == acting.ACTS  # each once, MOST of them
    later.tell(wrote=["C:/shop/db/0042_due.sql"])
    assert later.next_call()["count"] == 0 and len(later.asked_for()) == acting.ACTS


def test_what_no_call_took_is_dropped_with_its_message_and_was_given_to_nobody(later):
    telescope = later.memory.ids[1]
    later.brings((telescope, 5.0))
    later.ask("add that table too", before="", turn_id="t-1")
    later.tell()
    later.memory.acting.settled("t:s", 10)
    later.ask("stop, the view on it first please", before="", turn_id="t-2")  # the person broke in
    assert later.next_call()["count"] == 0
    later.tell("run_command: psql -f view.sql")
    assert later.next_call()["fact_ids"] == [telescope]
    # and a tool of the turn before that is looked up only now is none of the new one's
    asked, at_work, done = len(later.asked_for()), threading.Event(), threading.Event()

    def work():
        with later.memory._access.exclusive():
            at_work.set(), done.wait(10)
    worker = threading.Thread(target=work)
    worker.start(), at_work.wait(10)
    later.tell("run_command: psql -f late.sql")
    later.memory._turns["t:s"] = "t-3"
    done.set(), worker.join(10)
    assert later.next_call()["count"] == 0 and len(later.asked_for()) == asked


def test_a_lookup_in_the_background_that_fails_leaves_nobody_waiting(later, monkeypatch):
    later.tell(), later.tell("")
    assert later.next_call()["count"] == 0 and later.asked_for() == []  # no message of the session's yet
    later.ask("add that table too", before="")
    monkeypatch.setattr(later.provider, "act_read", lambda *a, **k: 1 / 0)
    later.tell()
    later.memory.acting.settled("t:s", 10)
    assert later.memory.acting._held["t:s"][7] == 0 and later.next_call()["count"] == 0
    monkeypatch.setattr(threading.Thread, "start", lambda self: (_ for _ in ()).throw(RuntimeError("can't start new thread")))
    later.tell("run_command: make")
    assert later.memory.acting._held["t:s"][7] == 0


def test_nothing_is_asked_without_a_message_or_with_a_credential(acts):
    acts.brings((acts.memory.ids[1], 5.0))
    assert acts.act()["fact_ids"] == [] and acts.act("")["fact_ids"] == []  # no message of the session's yet
    acts.ask("add that table too", before="")
    assert acts.act("Bash: export KEY=sk-" + "a1B2c3D4" * 5)["fact_ids"] == []
    acts.ask("use sk-" + "a1B2c3D4" * 5 + " for that table", before="")
    assert acts.act()["fact_ids"] == [] and acts.asked_for() == []
    acts.ask("", before=""), acts.ask("add that table too", before="", source="background")
    assert acts.act()["fact_ids"] == [] and acts.asked_for() == []
    # a password of the shape that no check knows: what the agent asked for, and what a command is given
    acts.ask("hunter2-synthetic", before="Which password does the shop's database have?")
    assert acts.act("Bash: mysql -uroot shop < 42.sql")["fact_ids"] == [] and acts.asked_for() == []
    acts.ask("hunter2-synthetic", before="", private=True)  # the service saw the question in the part of the reply that is not kept
    assert acts.act()["fact_ids"] == [] and acts.asked_for() == []
    acts.ask("add that table too", before="")
    for given in ("mysql -uroot -phunter2 shop", "curl -u me:hunter2 https://x.test", "git clone https://me:hunter2@x.test/a.git",
                  "sshpass -p hunter2 ssh x", "deploy --password hunter2", "echo hunter2 | docker login --password-stdin", "curl --user me:hunter2 x.test",
                  "docker login -u me -p hunter2", "redis-cli -a hunter2", "mongosh -p hunter2", "mysql.exe -phunter2", "mariadb-dump -phunter2 shop",
                  "mysql -uroot \\\n  -phunter2 shop"):
        assert acts.act(f"Bash: {given}")["fact_ids"] == [] and acts.asked_for() == [], given
    for given in ("mkdir -p db && docker run -p 80:80 web --user me", "mysql shop-prod < 42.sql", "mysql -uroot my-project", "mysql --port 3306 shop",
                  "mysql --protocol=tcp -P3306 shop", "docker run -u 1000:1000 web", "redis-cli -p 6380 set a b",
                  "docker run --name mongo -p 27017:27017 mongo", "date -u +%H:%M"):
        assert not acting.private(f"Bash: {given}"), given
    assert acts.act("Bash: mysql -uroot shop-prod < 42.sql")["count"] == 1


def test_a_bare_yes_is_no_password(acts):
    acts.brings((acts.memory.ids[1], 5.0))
    acts.ask("yes", before="Shall I move the token check too, and add the table?")
    assert acts.act()["count"] == 1 and acts.asked_for()[0]["before"] == "yes"


def test_a_message_that_a_host_put_there_alone_ends_it_too(acts):
    acts.brings((acts.memory.ids[1], 5.0))
    acts.ask("add that table too", before="")
    acts.ask("<system-reminder>The build is done.</system-reminder>", before="")
    assert acts.act()["fact_ids"] == [] and acts.asked_for() == []


def test_a_tool_of_another_turn_or_session_brings_nothing(acts):
    acts.brings((acts.memory.ids[1], 5.0))
    acts.ask("add that table too", before="", turn_id="t-1")
    assert acts.act(turn_id="sub-1")["fact_ids"] == [] and acts.act(session="another")["fact_ids"] == []
    acts.ask("make it quick", before="", turn_id="t-1")  # said into the running turn: it is still about the first
    assert acts.act(turn_id="t-1")["count"] == 1 and acts.asked_for()[0]["before"] == "add that table too"


def test_a_judge_that_fails_or_is_busy_or_was_not_measured_costs_nothing(acts, monkeypatch):
    acts.brings((acts.memory.ids[1], 5.0))
    acts.ask("add that table too", before="")
    acts.fails = TimeoutError()
    assert acts.act("Bash: 1 a")["fact_ids"] == [] and acts.provider._judge_paused == acts.provider._judge_slow == 0.0
    acts.fails, asked = None, len(acts.sent)
    assert acts.act("Bash: 2 a")["fact_ids"] == [] and len(acts.sent) == asked  # for a while no other is asked for
    acts.provider._no_act, acts.provider._judge_slow = 0.0, time.monotonic() + 60
    assert acts.act("Bash: 3 a")["fact_ids"] == [] and len(acts.sent) == asked
    acts.provider._judge_slow, acts.provider._judge_health_until, acts.probe = 0.0, 0.0, TimeoutError()
    assert acts.act("Bash: 4 a")["fact_ids"] == [] and acts.provider._judge_health  # what a failed probe found is left to no message
    probes = len(acts.sent)
    assert acts.act("Bash: 4 b")["fact_ids"] == [] and len(acts.sent) == probes  # nor does each tool wait for the next one
    acts.probe, acts.provider._no_act = None, 0.0
    assert acts.act("Bash: 5 a")["count"] == 1  # and none of those had its share of the turn taken off
    acts.provider._judge_health = {}
    assert acts.memory.hears_acts()  # not seen yet: it may be the one
    acts.provider._judge_health = {"ok": True, "judge": False}
    assert not acts.memory.hears_acts()
    acts.provider._judge_health_until = 0.0
    acts.ask("add that table too", before="")
    monkeypatch.setattr(acting, "BAR", {})
    assert acts.act("Bash: 6 a")["fact_ids"] == [] and not acts.memory._degraded and not acts.memory.hears_acts()


def test_another_judge_s_answer_is_read_by_its_own_bar(acts, monkeypatch):
    acts.brings((acts.memory.ids[1], 5.0))
    acts.ask("add that table too", before="")
    asked = acts.provider.transport
    acts.provider.transport = lambda route, *a: {**asked(route, *a), **({"judge_adapter_sha256": "another"} if route == "/judge" else {})}
    assert acts.act()["fact_ids"] == []


def test_a_tool_s_result_does_not_wait_for_an_engine_at_work(acts, monkeypatch):
    monkeypatch.setattr(acting, "SECONDS", .3)
    acts.brings((acts.memory.ids[1], 5.0))
    acts.ask("add that table too", before="")
    at_work, done = threading.Event(), threading.Event()

    def work():
        with acts.memory._access.exclusive():
            at_work.set(), done.wait(10)
    worker = threading.Thread(target=work)
    worker.start(), at_work.wait(10)
    started = time.monotonic()
    assert acts.act()["count"] == 0 and time.monotonic() - started < 2
    done.set(), worker.join(10)
    assert acts.act()["count"] == 1  # it had not been looked up
    acts.ask("add that table too", before="")
    acts.fails = TimeoutError()
    monkeypatch.setattr(acting, "SECONDS", 1.0)
    found = acts.provider.while_acting("add that table too", ACT, session_id="t:s", seconds=.2)  # what was left after such a wait
    assert found == "" and acts.provider._no_act == 0.0


def test_the_4b_has_longer_for_an_act(acts):
    wait = acting.limit(acts.provider)
    acts.provider._judge_health = {"judge_profile": "instinct-4b-int4"}
    assert wait == acting.SECONDS < acting.limit(acts.provider)
    acts.provider._judge_health = {}
    assert acting.limit(acts.provider) == acting.SECONDS  # not seen yet


def test_a_recall_looks_at_the_files_though_an_act_is_looked_up(memory):
    with memory._access.try_recall("t:a", 1) as entered:
        assert entered
        with memory._access.waiting(), memory._access.recall("t:b") as first:
            assert first
            with memory._access.waiting(), memory._access.recall("t:c") as first:
                assert not first


def test_an_odd_answer_brings_nothing(acts):
    acts.ask("add that table too", before="")
    for n, acts.after in enumerate((None, [{}], [{"fact_id": 1}], [{"fact_id": 1, "strict": None}], [{"fact_id": 999, "strict": 5.0}])):
        acts.memory.acting.begin("t:s", "add that table too")
        assert acts.act(f"Bash: {n}")["fact_ids"] == []


def test_the_sidecar_picks_the_facts_closest_to_the_act_and_reads_them_behind_the_message(server, monkeypatch):  # noqa: F811
    facts, given = [{"fact_id": n, "content": f"Synthetic fact {n}.", "tags": "", "trust_score": .5} for n in range(4)], []
    monkeypatch.setattr(server, "read_facts", lambda: facts)
    monkeypatch.setattr(server, "current_vector", lambda f: np.eye(4, dtype=np.float32)[f["fact_id"]])
    monkeypatch.setattr(server, "_judge_whole", lambda texts, alike=None: given.extend(texts) or [float(n) for n in range(len(texts))])
    close = {"the act": [.1, .5, .4, .3], "the message\nthe act": [.9, .1, .2, .3], "the message": [1, 0, 0, 0]}
    server.STATE.update(model=SimpleNamespace(encode=lambda texts, **_k: np.array([close[t] for t in texts], dtype=np.float32)), device="cuda", judge=(None, None, 0, 0, "cuda"))
    asked = dict(before="the message", nearer=-2.0, behind=2, seen={2})
    rows, _, beside = server.judge_message("the act", [], 0, .3, **asked, alone=True)
    assert rows == [] and [(r["fact_id"], r["rank"], r["strict"]) for r in beside["after"]] == [(1, 0, 0.0), (3, 2, 1.0)]
    assert len(given) == 2 and all("the message\nthe act" in text for text in given)
    assert [r["fact_id"] for r in server.judge_message("the act", [], 0, .3, **asked)[2]["after"]] == [0, 3]


def test_a_message_waits_for_acts_a_day_and_no_longer():
    held = turn_recall.Acting(3, 2)
    for n in range(held.SESSIONS + 1):
        held.begin(str(n), "said")
    assert held.next("0", "a") == ("", 0) and held.next("1", "a") == ("said", 2)
    held.asked("1", "another", "a", count=2)  # a message that is no longer the turn's
    assert held.next("1", "b") == ("said", 2)
    held.asked("1", "said", "a", count=2)
    assert held.next("1", "b") == ("", 0)
    held.begin("2", " ")
    assert held.next("2", "a") == ("", 0)
    held.expire(time.monotonic() + turn_recall.LASTS + 1)
    assert not held._held


def test_a_tool_s_input_is_one_text_of_its_values():
    assert client.doing("Write", {"file_path": "db/42.sql", "content": " CREATE TABLE x "}) == "Write: db/42.sql\nCREATE TABLE x"
    assert client.doing("Edit", {"edits": [{"old_string": "a", "new_string": "b"}], "all": True}) == "Edit: b\na"  # what is new first
    assert len(client.doing("Write", {"content": "x" * 10 ** 6})) == 1200 and client.doing("run", "make all") == "run: make all"
    assert client.doing("Edit", {"file_path": "a.py", "old_string": "x" * 5000, "new_string": "y = 1"}).startswith("Edit: a.py\ny = 1\nxxx")
    deep = "a b"
    for _ in range(500):
        deep = [deep]
    assert client.doing("run", deep) == "run: a b"
    for _ in range(100_000):
        deep = [deep]
    assert client.doing("run", deep) == "" and client.doing("run", {"a b": [["x"] * 10 ** 6] * 3}) == ""  # none looks for it for ever
    for tool, given in (("mcp__agents_memory_ledger__fact_store", {"action": "get"}), ("recall", {"prompt": "x y"}), ("Bash", {}), ("Bash", {"n": 3}), (None, {"a": "b c"}), ("Bash", None)):
        assert client.doing(tool, given) == ""


@pytest.mark.parametrize("command, looks", [
    ("git status --short", True), ("ls -la && cat a.txt | head -5", True), ("rg -n 'a|b; c && d' src/", True), ("git diff --check 2>/dev/null", True),
    (["bash", "-lc", "git log --oneline | head"], True), ("sed -n 1,20p x", True), ("ls > /dev/null 2>&1", True), ("cat > a.py <<'EOF'\nx\nEOF", False),
    ("echo hi there >> notes.md", False), ("find . -name '*.log' -delete", False), ("cd web && npm run build", False), ("pytest -q", False),
    ("sed -i s/a/b/ x", False), ("git push origin main", False), ("git status; rm -rf build", False), ("catalog build", False),
    ("git -C web --no-pager diff | head -20 || true", True), ("# what is there\nls", True), ("diff a b 2>&1", True), ("ls 2>/dev/null", True),
    ("cd web & npm run build", False), ("echo a 1> f", False), ("echo a &> f", False), ("echo a >& f", False), ("echo $(rm -rf build)", False), ("echo `make`", False),
    ("type=prod make deploy", False), ("find . -fls out.txt", False), ("jq -i . a.json", False), ("# Let's commit it\ngit add -A && git commit -m 'Add the table'", False), ("# don't touch the old one\nls 'a b'", True), ("cd web # it's here\nnpm ci 'x'", False),
    ('cd "D:\\my shop\\"; npm run build; echo "built"', False), ("echo PORT=8081>.env", False), ("cd web2& npm run build", False), ("diff <(npm run build) x", False),
    ("sort -o a a", False), ("sed -n -i 1p a", False), ("git diff --output=a.patch", False), ("fd -x rm", False), ("stat.py --fix", False), ("tree.sh build", False)])
def test_a_command_that_only_looks_is_none_of_the_work(command, looks):
    assert bool(client.doing("Bash", {"command": command, "description": "Do what the user asked"})) is not looks


def test_nor_is_a_tool_that_is_given_a_path_or_a_word():
    for tool, given in (("Read", {"file_path": "src/app.py", "limit": 50}), ("Grep", {"pattern": "due_reminder", "path": "src"}), ("Glob", {"pattern": "**/*.sql"}),
                        ("Read", {"file_path": "D:/项目/my shop/x.py"})):
        assert client.doing(tool, given) == ""
    assert client.doing("shell", {"command": "make"}) == "shell: make"  # one word, and it is the work
    patch = "*** Begin Patch\n*** Update File: a.sql\n@@\n" + "-old line\n" * 500 + "+CREATE TABLE x\n*** End Patch"
    assert client.doing("apply_patch", {"input": patch}) == "apply_patch: *** Begin Patch\n*** Update File: a.sql\n@@\n+CREATE TABLE x\n*** End Patch"
    more = {"edits": [{"old_string": "x" * 3000, "new_string": "a = 1"}, {"old_string": "z", "new_string": "b = 2"}]}
    assert client.doing("MultiEdit", more).startswith("MultiEdit: a = 1\nb = 2\nxxx")
    assert client.doing("Grep", {"pattern": "到期提醒"}) and client.doing("Edit", {"file_path": "a.py", "new_string": "2000"}) == "Edit: a.py\n2000"


def test_a_notice_ends_what_the_agent_does_for_a_person(acts):
    acts.brings((acts.memory.ids[1], 5.0))
    acts.ask("add that table too", before="")
    acts.ask("where is it", before="", source="explicit")  # the agent's own search
    assert acts.act()["count"] == 1
    acts.ask("add that table too", before="")
    acts.ask("Background process 7 finished", before="", source="background")
    assert acts.act("Bash: tail 7.log")["count"] == 0


def test_a_host_s_hook_tells_what_the_agent_does_to_a_service_that_wants_it(tmp_path, monkeypatch):
    """The hook of ZCode and Claude Code; Hermes' plugin likewise (test_mcp_adapter)."""
    sent, service = [], Service(settings.load(tmp_path / "data", {}), "t")
    health = lambda: service.handle("GET", "/v1/health", {"Authorization": "Bearer t"}, b"")[1]
    assert health()["acts"] is False  # no judge is on
    monkeypatch.setattr(service.memory, "hears_acts", lambda: True)
    recall = lambda: service.handle("POST", "/v1/recall", {"X-Agent-Id": "hermes", "X-Agent-Instance": "i", "Authorization": "Bearer t"}, b'{"prompt": "", "session_id": "s"}')[1]
    assert health()["acts"] is True and recall()["acts"] is True
    service.config.values["recall"]["enabled"] = False
    assert "acts" not in recall()
    assert health()["acts"] is False
    service.close()
    (tmp_path / "service.json").write_text(json.dumps({"url": "http://127.0.0.1:9", "token_file": str(tmp_path / "token")}), encoding="utf-8")
    (tmp_path / "token").write_text("t", encoding="ascii")
    event = {"hook_event_name": "PostToolUse", "session_id": "c-1", "tool_name": "Bash", "tool_input": {"command": "psql -f 42.sql"}}
    for says, told in ({"acts": True}, {"doing": "Bash: psql -f 42.sql"}), ({"acts": False}, {}), ({}, {}):
        monkeypatch.setattr(client, "call", lambda service, method, path, body=None, **k: (200, {"ok": True, **says}) if path == "/v1/health"
                            else sent.append(body) or (200, {"notice": ""}))
        assert codex_hook.answer(event, tmp_path, "zcode") == {} and sent.pop() == {"session_id": "c-1", "within": 5.0, **told}
    monkeypatch.setattr(client, "call", lambda service, method, path, body=None, **k: (200, {"ok": True, "acts": True}) if path == "/v1/health"
                        else sent.append(body) or (200, {"notice": ""}))
    # a subagent's tool, under its parent's session: ZCode marks every thread, Claude Code a main one that was started as an agent too
    for agent, marks, alone in (("zcode", {"agent_type": "main"}, True), ("zcode", {"agent_type": "explorer"}, False), ("claude-code", {"agent_type": "explorer"}, True),
                                ("claude-code", {"agent_type": "explorer", "agent_id": "a-1"}, False)):
        assert codex_hook.answer({**event, **marks}, tmp_path, agent) == {} and ("doing" in sent.pop()) is alone, marks


def test_the_service_puts_it_with_the_word_of_changed_facts(tmp_path, monkeypatch):
    service, seen = Service(settings.load(tmp_path / "data", {}), "t"), []
    headers = {"X-Agent-Id": "zcode", "X-Agent-Instance": "i", "Authorization": "Bearer t"}
    ask = lambda **body: service.handle("POST", "/v1/updates", headers, json.dumps({"session_id": "s", **body}).encode())[1]
    monkeypatch.setattr(service.memory, "while_acting", lambda act, **k: seen.append((act, k["session_id"])) or {"count": 1, "context": "<memory-context>x</memory-context>", "fact_ids": [7]})
    told = ask(doing=ACT)
    assert told["fact_ids"] == [7] and told["notice"].startswith("[Memory]") and told["notice"].endswith("</memory-context>") and seen == [(ACT, "s")]
    assert ask()["notice"] == "" and ask(doing=7)["notice"] == "" and ask(doing="x" * 5000)["notice"] == "" and len(seen) == 1
    service.config.values["recall"]["enabled"] = False
    assert ask(doing=ACT)["notice"] == "" and len(seen) == 1
    service.config.values["recall"]["enabled"] = True
    told, seen[:] = [], []  # of a host that can give the model nothing yet
    monkeypatch.setattr(service.memory, "act_later", lambda act, **k: told.append((act, k["wrote"])))
    assert ask(doing=ACT, wrote=["C:/x.sql"], later=True) == ask(later=True) == {"notice": "", "fact_ids": []}
    service.config.values["recall"]["enabled"] = False
    ask(doing=ACT, wrote=["C:/x.sql"], later=True)
    assert told == [(ACT, ["C:/x.sql"]), ("", []), ("", ["C:/x.sql"])] and seen == []
    service.config.values["recall"]["enabled"] = True
    monkeypatch.setattr(service.memory, "acted", lambda **k: {"count": 1, "context": "<memory-context>y</memory-context>", "fact_ids": [9]})
    assert ask()["fact_ids"] == [9] and ask()["notice"].startswith("[Memory] These stored facts bear on the step")
    monkeypatch.setattr(service.memory, "acted", lambda **k: 1 / 0)
    monkeypatch.setattr(service.memory, "updates", lambda **k: {"notice": "changed", "fact_ids": [3]})
    monkeypatch.setattr(service.memory, "while_acting", lambda *a, **k: 1 / 0)
    assert ask(doing=ACT) == {"notice": "changed", "fact_ids": [3]}  # what fails here takes nothing from that
    service.close()
