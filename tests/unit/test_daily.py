"""The daily review: what the user typed is read from each agent's own records, only after their yes and only from
the agents they named; a connected agent asks them, a few times at most. Synthetic records in temporary homes."""
import json
import re
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone

import pytest

from agents_memory_ledger import __main__, alike, daily, said
from agents_memory_ledger.adapters.hosts.common import remember

NOW = time.time()
KEY = "DEPLOY_TOKEN=9f8e7d6c5b4a3f2e1d0c"
UMBRELLA = "Where is the red umbrella beside the garden gate?"


def iso(ago=600.0):
    return datetime.fromtimestamp(NOW - ago, timezone.utc).isoformat().replace("+00:00", "Z")


def lines(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")


@pytest.fixture
def homes(tmp_path, monkeypatch):
    """One person, six agents, each with its own way to keep a conversation."""
    home = tmp_path / "home"
    home.mkdir()
    for name in ("USERPROFILE", "HOME"):
        monkeypatch.setenv(name, str(home))
    monkeypatch.setenv("CODEX_HOME", str(home / ".codex"))
    monkeypatch.setenv("HERMES_HOME", str(home / ".hermes"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home / ".claude"))
    monkeypatch.setenv("XDG_DATA_HOME", str(home / "share"))

    def claude(text, ago=600.0, **more):
        return {"type": "user", "timestamp": iso(ago), "sessionId": "c1", "cwd": "C:\\work\\garden",
                "message": {"role": "user", "content": text}, **more}

    lines(home / ".claude/projects/C--work-garden/c1.jsonl", [
        claude("以后提交说明一律用英文", origin={"kind": "human"}), claude("以后提交说明一律用英文", origin={"kind": "human"}),
        claude("three days ago", ago=3 * 86400), claude("/clear"), claude("a hook's words", isMeta=True),
        claude("another agent's words", origin={"kind": "agent"}), claude("a subagent's task", isSidechain=True),
        claude([{"type": "tool_result", "content": "a tool's output"}]), claude("<local-command-stdout>x</local-command-stdout>"),
        claude(f"use {KEY} from now on"),
        claude('look at this <pasted_content id="1">\npasted words\n</pasted_content id="1">', ago=500)])

    def codex(session, source, *texts):
        lines(home / f".codex/sessions/2026/12/23/rollout-{session}.jsonl", [
            {"type": "session_meta", "timestamp": iso(), "payload": {"id": session, "cwd": "/work/shed", "source": source}},
            *({"type": "response_item", "timestamp": iso(400), "payload": {
                "type": "message", "role": role, "content": [{"type": "input_text", "text": text}]}} for role, text in texts)])

    codex("x1", "vscode", ("developer", "a developer's words"), ("user", "<environment_context>\n</environment_context>"),
          ("user", "# Files mentioned by the user:\n\n## a.pdf: D:/a.pdf\n\n## My request for Codex:\nThe shed key is under the pot."))
    codex("x2", {"subagent": "review"}, ("user", "a subagent's task"))
    codex("x3", "exec", ("user", "a program's prompt"))

    (home / ".hermes").mkdir()
    with sqlite3.connect(home / ".hermes/state.db") as db:
        db.execute("CREATE TABLE sessions (id TEXT, source TEXT, cwd TEXT)")
        db.execute("CREATE TABLE messages (session_id TEXT, role TEXT, content TEXT, timestamp REAL, active INTEGER, "
                   "compacted INTEGER, observed INTEGER, _compressed_summary INTEGER, display_kind TEXT)")
        db.executemany("INSERT INTO sessions VALUES (?, ?, ?)", [("h1", "desktop", None), ("h2", "cron", None)])
        db.executemany("INSERT INTO messages VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", [
            ("h1", "user", "My sister Ana waters the beds.", NOW - 300, 1, 0, 0, 0, None),
            ("h1", "user", "Said before the summary.", NOW - 290, 0, 1, 0, 0, None),
            ("h1", "user", "taken back", NOW - 280, 0, 0, 0, 0, None), ("h1", "user", "a summary", NOW - 270, 1, 0, 0, 1, None),
            ("h1", "user", "a notice", NOW - 260, 1, 0, 0, 0, "process_complete"),
            ("h1", "assistant", "an answer", NOW - 250, 1, 0, 0, 0, None), ("h2", "user", "a cron prompt", NOW - 240, 1, 0, 0, 0, None)])
    db.close()

    for path in (home / ".zcode/cli/db/db.sqlite", home / "share/opencode/opencode.db"):
        path.parent.mkdir(parents=True)
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE session (id TEXT, parent_id TEXT, directory TEXT)")
            db.execute("CREATE TABLE message (id TEXT, session_id TEXT, time_created INTEGER, data TEXT)")
            db.execute("CREATE TABLE part (id TEXT, message_id TEXT, time_created INTEGER, data TEXT)")
            at = int((NOW - 200) * 1000)
            db.executemany("INSERT INTO session VALUES (?, ?, ?)", [("s1", None, "/work/pond"), ("s2", "s1", "/work/pond")])
            for n, (session, message, part) in enumerate([
                    ("s1", {"role": "user"}, {"type": "text", "text": f"The pond pump runs at night ({path.stem})."}),
                    ("s1", {"role": "user"}, {"type": "text", "text": "put in by the host", "synthetic": True}),
                    ("s1", {"role": "assistant"}, {"type": "text", "text": "an answer"}),
                    ("s2", {"role": "user"}, {"type": "text", "text": "a subagent's task"})]):
                db.execute("INSERT INTO message VALUES (?, ?, ?, ?)", (f"m{n}", session, at, json.dumps(message)))
                db.execute("INSERT INTO part VALUES (?, ?, ?, ?)", (f"p{n}", f"m{n}", at, json.dumps(part)))
        db.close()

    lines(home / ".gemini/antigravity/brain/a1/.system_generated/logs/transcript.jsonl", [
        {"source": "USER_EXPLICIT", "type": "USER_INPUT", "created_at": iso(100),
         "content": "<USER_REQUEST>\nNever prune the fig tree.\n</USER_REQUEST>\n<ADDITIONAL_METADATA>\nx\n</ADDITIONAL_METADATA>"},
        {"source": "MODEL", "type": "PLANNER_RESPONSE", "created_at": iso(90), "content": "USER_EXPLICIT is a word"}])
    return home


def gather(data, agents, **more):
    from agents_memory_ledger.engine.semantic import secret_in

    return said.gather(data, agents, NOW - 86400, NOW, secret_in, **more)


def test_only_what_the_user_typed_is_read_from_each_agents_records(homes, tmp_path):
    data = tmp_path / "data"
    assert set(said.here(data)) == set(said.AGENTS)
    found = {agent: gather(data, [agent]) for agent in said.AGENTS}
    texts = {agent: [text for talk in one["talks"] for _, text in talk["said"]] for agent, one in found.items()}
    assert texts == {
        "claude-code": ["以后提交说明一律用英文", "look at this"], "codex": ["The shed key is under the pot."],
        "hermes": ["My sister Ana waters the beds.", "Said before the summary."],
        "zcode": ["The pond pump runs at night (db)."], "opencode": ["The pond pump runs at night (opencode)."],
        "antigravity": ["Never prune the fig tree."]}
    assert found["claude-code"]["with_credentials_left_out"] == 1 and KEY not in json.dumps(found)
    assert found["claude-code"]["talks"][0]["project"] == "garden" and found["codex"]["talks"][0]["project"] == "shed"
    # in order, by conversation; the review's own task, sent to an agent as a message, is not the user's
    together = gather(data, said.AGENTS, skip="fig tree")
    assert [talk["agent"] for talk in together["talks"]][:3] == ["claude-code", "codex", "hermes"]
    assert together["messages"] == 7


def test_a_long_day_is_cut_and_a_broken_record_stops_no_other(homes, tmp_path, monkeypatch):
    monkeypatch.setattr(said, "MOST", 60)
    cut = gather(tmp_path, ["codex", "hermes"])
    assert cut["messages"] == 2 and cut["older_left_out"] == 1  # the latest are kept
    monkeypatch.setattr(said, "LONGEST", 20)
    assert all(len(text) <= 20 for talk in gather(tmp_path, ["hermes"])["talks"] for _, text in talk["said"])
    (homes / ".hermes/state.db").write_bytes(b"not a database at all, but long enough to be read as one" * 30)
    broken = gather(tmp_path, ["hermes", "antigravity"])
    assert "DatabaseError" in broken["unread"]["hermes"] and broken["messages"] == 1


def test_nothing_is_read_before_the_user_said_yes_and_then_only_whom_they_named(homes, tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(daily.client, "ensure", lambda _: {})
    asked = []

    def call(_service, method, path, body, timeout):
        asked.append((method, path, *([body["texts"]] if body else [])))
        if path == "/v1/daily/facts":
            return 200, {"facts": [{"fact_id": 9, "content": "every fact"}], "facts_left_for_later": 1}
        return 200, {"facts": [{"fact_id": 7, "content": "a stored fact"}]}

    monkeypatch.setattr(daily.client, "call", call)
    monkeypatch.setattr(said, "gather", lambda *_, **__: pytest.fail("read without a yes"))
    for before in (None, {"by": ""}, {"by": "off"}):
        if before:
            daily._save(data, before)
        with pytest.raises(ValueError, match="no record was read"):
            daily.since_last(data)
        with pytest.raises(ValueError, match="not said yes"):
            daily.job(data)
    monkeypatch.undo()
    monkeypatch.setattr(daily.client, "ensure", lambda _: {})
    monkeypatch.setattr(daily.client, "call", call)
    for name, value in (("USERPROFILE", homes), ("HOME", homes), ("HERMES_HOME", homes / ".hermes"), ("CODEX_HOME", homes / ".codex")):
        monkeypatch.setenv(name, str(value))

    with pytest.raises(ValueError, match="--read names"):
        daily.allow(data, "codex,telepathy", "hermes")
    with pytest.raises(ValueError, match="none yet"):  # only a connected agent can do it
        daily.allow(data, "codex", "hermes")
    remember(data, "hermes", homes / ".hermes")
    daily.allow(data, "codex, hermes", "hermes")
    (data / "standing.md").write_text("- Answer in Chinese.\n", encoding="utf-8")
    first = daily.since_last(data)
    assert first["standing"] == ["Answer in Chinese."]
    assert {talk["agent"] for talk in first["talks"]} == {"codex", "hermes"} and first["stored"][0]["fact_id"] == 7
    assert re.fullmatch(r"\d\d-\d\d \d\d:\d\d The shed key is under the pot\.", first["talks"][0]["said"][0])
    assert asked == [("GET", "/v1/daily/facts"),
                     ("POST", "/v1/near", ["The shed key is under the pot.", "My sister Ana waters the beds.",
                                           "Said before the summary."])]
    assert first["facts"][0]["fact_id"] == 9 and "Said before the summary." in daily.words(data)
    second = daily.since_last(data)  # from where the last look ended, and the facts once a week
    assert second["talks"] == [] and second["stored"] is None and "facts" not in second and len(asked) == 2
    assert "facts" in daily.since_last(data, tidy=True)
    daily._save(data, {**daily.state(data), "tidied": int(NOW) - 7 * 86400})
    assert "facts" in daily.since_last(data)

    def refuse(*_):
        raise PermissionError("a sandbox")

    daily._save(data, {**daily.state(data), "last": int(NOW) - 6 * 86400})
    monkeypatch.setattr(daily, "_save", refuse)  # the look cannot be marked: a day, never the same week again
    monkeypatch.setattr(daily.client, "call", lambda *_, **__: (_ for _ in ()).throw(OSError("no service")))
    unmarked = daily.since_last(data)
    assert unmarked["from"] == daily._day(time.time() - 86400) and unmarked["messages"] == 3 and unmarked["stored"] is None


def test_the_task_fits_the_agent_that_runs_it(homes, tmp_path):
    data = tmp_path / "data"
    for agent, home in (("codex", homes / ".codex"), ("hermes", homes / ".hermes"), ("zcode", homes / ".zcode/cli/config.json")):
        remember(data, agent, home)
    about = daily.about(data)
    assert set(about["can_do_it"]) == {"codex", "hermes"} and about["no_scheduler_known"] == ["zcode"]
    assert "claude-code" in about["records_here"]  # readable, though not connected

    hermes = daily.allow(data, "codex", "hermes")["task"]
    script = homes / ".hermes/scripts" / hermes["script"]
    assert hermes["enabled_toolsets"] == [] and "[SILENT]" in hermes["prompt"] and "--said" in script.read_text(encoding="utf-8")
    codex = daily.allow(data, "codex", "codex")["task"]
    assert codex["prompt"].startswith(daily.MARK) and "--said" in codex["prompt"] and "script" not in codex
    assert daily.about(data)["by"] == "codex" and daily.about(data)["read"] == ["codex"]
    stopped = daily.off(data)
    assert "codex" in stopped["next"] and not script.exists() and daily.about(data)["by"] == "off"


def test_the_script_tells_hermes_not_to_start_the_agent_for_nothing(tmp_path):
    for talks in ([], [{"agent": "codex", "said": ["12-23 10:00 以后用英文 📎"]}]):
        answer = tmp_path / "answer.py"
        answer.write_text(f"import json; print(json.dumps({{'talks': {talks!r}}}))", encoding="utf-8")
        script = tmp_path / "script.py"
        script.write_text(daily._HERMES.format(command=[sys.executable, str(answer)]), encoding="utf-8")
        out = subprocess.run([sys.executable, str(script)], capture_output=True, encoding="utf-8", check=True).stdout
        last = json.loads(out.strip().splitlines()[-1])
        assert last == ({"talks": talks} if talks else {"wakeAgent": False})


def test_a_connected_agent_asks_the_user_a_few_times_until_they_answer(memory, monkeypatch):
    def told(session, source="person"):
        return "[Memory setup" in memory.recall(UMBRELLA, agent="codex", session_id=session, source=source)["block"]

    assert not told("a")  # no adapter was installed from here: nobody to do it, nothing said
    first = daily.offer(memory.data_dir)
    assert str(memory.data_dir) in first and "--off" in first
    assert not told("b", "explicit") and not told("b", "background")  # not the user's message
    assert told("b") and not told("c")
    clock = time.time()
    for day in range(1, 6):
        monkeypatch.setattr(daily.time, "time", lambda day=day: clock + day * 86401)
        assert told(f"day {day}") == (day < daily.TELLS)
    daily._save(memory.data_dir, {"by": ""})
    daily.off(memory.data_dir)
    assert not told("d") and daily.offer(memory.data_dir) == ""


def test_after_a_yes_nobody_asks_again_but_a_task_never_seen_is_mentioned(memory, homes, monkeypatch):
    def told(session):
        block = memory.recall(UMBRELLA, agent="codex", session_id=session, source="person")["block"]
        return block[block.index("[Memory setup"):] if "[Memory setup" in block else ""

    remember(memory.data_dir, "hermes", homes / ".hermes")
    daily.offer(memory.data_dir)
    daily.allow(memory.data_dir, "codex", "hermes")
    clock, days = time.time(), []
    monkeypatch.setattr(daily.time, "time", lambda: clock + (days[-1] if days else 0) * 86401)
    seen = []
    for day in range(7):
        days.append(day)
        seen.append(told(f"day {day}"))
    assert [bool(text) for text in seen] == [False, False, True, True, True, False, False]
    assert "--job" in seen[2] and "whether they want it, and say" not in seen[2]  # not the question again
    daily.allow(memory.data_dir, "codex,hermes", "hermes")
    monkeypatch.setattr(daily.client, "ensure", lambda _: (_ for _ in ()).throw(OSError("no service")))
    daily.since_last(memory.data_dir)  # it ran: silence from here on, a changed list of records included
    daily.allow(memory.data_dir, "codex", "hermes")
    for day in range(7, 12):
        days.append(day)
        assert not told(f"day {day}")


def test_an_install_says_what_to_ask_and_the_command_line_takes_the_answer(homes, tmp_path, capsys):
    data = str(tmp_path / "data")

    def run(*argv):
        code = __main__.main([*argv, "--data-dir", data])
        out = capsys.readouterr()
        return code, json.loads(out.out or out.err)

    assert "whether they want it" in run("agents", "install", "hermes")[1]["daily_review"]
    assert "Ask the user" in run("daily")[1]["ask"]
    assert run("daily", "--read", "codex")[0] == 1  # both or neither
    assert run("daily", "--read", "codex", "--by", "hermes")[1]["task"]["script"] == daily.SCRIPT
    assert run("daily", "--job")[1]["by"] == "hermes"
    assert "daily_review" not in run("agents", "install", "hermes")[1]  # answered: not asked again
    assert run("daily", "--off")[1]["by"] == "off"


def test_the_stored_facts_close_to_what_was_said_are_found_without_counting_a_recall(memory, monkeypatch):
    umbrella, telescope, _ = memory.ids

    def counts():
        return [tuple(row) for row in memory.provider.store.read("SELECT fact_id, retrieval_count FROM facts")]

    before = counts()
    assert [fact["fact_id"] for fact in memory.near(["the red umbrella by the gate"])] == [umbrella]
    assert memory.near(["nothing alike whatsoever"]) == [] and memory.near([]) == []
    asked = []

    def sidecar(route, body, timeout):
        asked.append(body["query"])
        if len(asked) > 2:
            raise OSError("gone")
        return {"candidates": [{"fact_id": telescope, "cos": 0.6}, {"fact_id": umbrella, "cos": 0.6 + len(asked) / 10}]}

    monkeypatch.setattr(memory.provider, "_sem_enabled", True)
    monkeypatch.setattr(memory.provider, "_sidecar", sidecar)
    assert alike.near(memory.provider, ["one", "two"], memory._access.exclusive) == [umbrella, telescope]
    assert alike.near(memory.provider, ["a copper telescope", "the umbrella"], memory._access.exclusive) == [telescope, umbrella]
    assert len(asked) == 3  # it failed once and was not asked again
    assert counts() == before
