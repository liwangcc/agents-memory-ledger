"""Antigravity: its hooks (what they send the service and give back) and their registration in a stand-in for its
configuration directory, with the doctor and the command line."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from agents_memory_ledger import doctor
from agents_memory_ledger.__main__ import main
from agents_memory_ledger.adapters import antigravity, install

SRC = Path(__file__).resolve().parents[2] / "src"


def test_the_hook_recalls_once_per_user_message_and_tells_of_changes_after_a_tool(monkeypatch, tmp_path):
    sent, answers = [], {"/v1/recall": (200, {"context": "<memory-context>…</memory-context>", "indicator": "x"}),
                         "/v1/updates": (200, {"notice": "[Memory update] #4 changed"})}
    monkeypatch.setattr(antigravity.client, "ensure", lambda data_dir, wait: {"token": "t"})
    monkeypatch.setattr(antigravity.client, "find", lambda data_dir: {"token": "t"})
    monkeypatch.setattr(antigravity.client, "call",
                        lambda service, method, path, body, **more: sent.append((path, body)) or answers[path])
    turn = {"conversationId": "c-1", "lastUserInput": "提交信息用什么语言？", "invocationNum": 0, "initialNumSteps": 3}
    # the system message alone: Antigravity drops the whole injection for a field it does not know (metadata)
    assert antigravity.answer(turn, tmp_path, "antigravity") == {
        "injectSteps": [{"systemMessage": {"systemMessage": "<memory-context>…</memory-context>"}}]}
    # a background task's end opens a turn with the same message: the same turn id, which the service recalls once
    antigravity.answer({**turn, "initialNumSteps": 9}, tmp_path, "antigravity")
    (_, first), (_, woken) = sent
    assert first["source"] == "unverified" and first["session_id"] == "c-1" and first["turn_id"] == woken["turn_id"]
    envelope = f"<USER_REQUEST>{turn['lastUserInput']}</USER_REQUEST><ADDITIONAL_METADATA>new</ADDITIONAL_METADATA>"
    antigravity.answer({**turn, "lastUserInput": envelope}, tmp_path, "antigravity")
    assert sent[-1][1]["turn_id"] == first["turn_id"]
    assert antigravity.answer({**turn, "lastUserInput": "<system>notice</system>"}, tmp_path, "antigravity") == {}
    assert len(sent) == 3
    other = antigravity.answer({**turn, "lastUserInput": "Another question"}, tmp_path, "antigravity")
    assert other and sent[-1][1]["turn_id"] != first["turn_id"]
    after = antigravity.answer({**turn, "invocationNum": 2}, tmp_path, "antigravity")
    assert after == antigravity.injected("[Memory update] #4 changed")
    assert sent[-1] == ("/v1/updates", {"session_id": "c-1", "within": 7.0})
    answers["/v1/updates"] = (200, {"notice": ""})
    assert antigravity.answer({**turn, "invocationNum": 3}, tmp_path, "antigravity") == {}
    assert antigravity.answer({**turn, "conversationId": ""}, tmp_path, "antigravity") == {}
    assert antigravity.answer({**turn, "lastUserInput": "  "}, tmp_path, "antigravity") == {}


def ran(name, args, **more) -> dict:
    """PostToolUse, as in https://antigravity.google/docs/hooks/."""
    return {"toolCall": {"id": "toolu_01", "name": name, "args": args}, "stepIdx": 5, "result": "Command exited with code 0.", "error": "",
            "hookEventName": "PostToolUse", "cwd": "C:/shop" if sys.platform == "win32" else "/shop", "conversationId": "c-1", "rootConversationId": "c-1", "workspacePaths": [],
            "modelName": "gemini-3.6-flash-medium", "lastUserInput": "add that table too", **more}


@pytest.fixture
def told(monkeypatch, tmp_path):
    """What the service is told of a tool, by a hook that never has anything for Antigravity."""
    sent, service = [], {"token": "t", "acts": True, "later": True}
    monkeypatch.setattr(antigravity.client, "ensure", lambda *a, **k: 1 / 0)  # it starts none
    monkeypatch.setattr(antigravity.client, "find", lambda data_dir: service)
    monkeypatch.setattr(antigravity.client, "call", lambda service, method, path, body, **more: sent.append((path, body)) or (200, {"notice": "x"}))

    def tell(event, acts=True, later=True):
        sent.clear()
        service.update(acts=acts, later=later)
        assert antigravity.answer(event, tmp_path, "antigravity") == {}
        assert all(path == "/v1/updates" and body.pop("later") is True and body.pop("session_id") == "c-1" for path, body in sent)
        return sent[0][1] if sent else None
    return tell


def test_what_a_tool_did_goes_to_the_service_by_the_names_it_knows(told):
    sql = str(Path("C:/shop/db/42.sql" if sys.platform == "win32" else "/shop/db/42.sql"))
    assert told(ran("run_command", {"CommandLine": "psql -f db/42.sql", "WaitMsBeforeAsync": 5000, "toolSummary": "Run it"})) == {"doing": "run_command: psql -f db/42.sql"}
    assert told(ran("write_file", {"Content": "CREATE TABLE x ()", "Path": "db/42.sql", "Overwrite": True, "ArtifactMetadata": {"Summary": "no"}})) == {
        "wrote": [sql], "doing": "write_file: db/42.sql\nCREATE TABLE x ()"}
    edit = {"wrote": [sql], "doing": "edit_file: db/42.sql\nbigint\nint"}  # what it takes out comes last
    assert told(ran("edit_file", {"Path": "db/42.sql", "Target": "int", "Replacement": "bigint"})) == edit
    # the names it has retired, and the other way of writing them
    assert told(ran("replace_file_content", {"TargetFile": "db/42.sql", "TargetContent": "int", "ReplacementContent": "bigint", "StartLine": 3})) == edit
    assert told(ran("edit_file", {"path": "db/42.sql", "target": "int", "replacement": "bigint"})) == edit
    chunks = [{"TargetContent": "int", "ReplacementContent": "bigint", "AllowMultiple": False}]
    assert told(ran("multi_replace_file_content", {"TargetFile": "db/42.sql", "ReplacementChunks": chunks})) == edit
    assert told(ran("write_to_file", {"TargetFile": "db/42.sql", "CodeContent": "x = 1"}))["doing"] == "write_file: db/42.sql\nx = 1"
    assert told(ran("run_command", {"command_line": "make"})) == {"doing": "run_command: make"}
    # a subagent's tool, and a service that has no use for it: its own change to a document is known all the same
    assert told(ran("edit_file", {"Path": "db/42.sql", "Replacement": "x"}, rootConversationId="c-0")) == {"wrote": [sql]}
    assert told(ran("edit_file", {"Path": "db/42.sql", "Replacement": "x"}), acts=False) == {"wrote": [sql]}
    # a service that was not started again since an update gives its answer at once, where nobody reads it
    assert told(ran("edit_file", {"Path": "db/42.sql", "Replacement": "x"}), later=False) is None


@pytest.mark.parametrize("event", [
    *(ran("run_command", {"CommandLine": looks}) for looks in ("git status --short", "ls -la", "cat a.txt | head", "")),
    ran("read_file", {"Path": "a.sql"}), ran("call_mcp_tool", {"ServerName": "agents_memory_ledger", "ToolName": "fact_store", "Arguments": {"action": "change"}}),
    ran("run_command", {"CommandLine": "make x"}, error="denied"), ran("run_command", {"Line": "make x"}), ran("run_command", None), ran("run_command", "make x"),
    ran("run_command", ["make x"]), ran("run_command", {"CommandLine": {"a": 1}}), ran("run_command", {"CommandLine": 3}), ran(None, {}), ran(["run_command"], {}), ran("edit_file", {}),
    ran("run_command", {"CommandLine": "make x"}, toolCall="run_command"), ran("run_command", {"CommandLine": "make x"}, conversationId=7),
    {"conversationId": "c-1", "stepIdx": 5, "error": "", "lastUserInput": "add that table too"}])  # an older version's, which names no tool
def test_what_only_looks_or_is_not_known_is_told_to_nobody(told, event):
    assert told(event) is None


def test_the_hook_s_process_always_answers_in_json_it_is_known_by(tmp_path):
    """Nothing serves that directory, and nothing is started there; and what is no event at all."""
    for given in (json.dumps(ran("run_command", {"CommandLine": "make x"})), "", "[1]", "{", '{"conversationId": "c-1", "toolCall": {"args": ' + "[" * 9000):
        out = subprocess.run([sys.executable, "-m", "agents_memory_ledger.adapters.antigravity", "--data-dir", str(tmp_path)], input=given.encode(),
                             capture_output=True, timeout=60, env={**os.environ, "PYTHONPATH": str(SRC)})
        assert (out.returncode, out.stdout) == (0, b"{}"), (given[:40], out)
    assert not any(tmp_path.iterdir())


def test_antigravity_install_status_repair_and_remove(tmp_path, capsys, monkeypatch):
    home, data = tmp_path / "gemini-config", tmp_path / "data"
    home.mkdir()
    (home / "mcp_config.json").write_text(json.dumps({"mcpServers": {"other": {"command": "x"}}}), encoding="utf-8")
    (home / "hooks.json").write_text(json.dumps({"someone-else": {"PreInvocation": []}}), encoding="utf-8")
    assert install.antigravity_status(data, home) == {"home": str(home), "mcp_server": "missing", "hook": "missing"}
    done = install.install_antigravity(data, home)
    assert done["mcp_server"] == done["hook"] == "installed" and "unasked_agents" in done["approvals"]
    config = json.loads((home / "mcp_config.json").read_text(encoding="utf-8"))
    hooks = json.loads((home / "hooks.json").read_text(encoding="utf-8"))
    assert config["mcpServers"]["other"] == {"command": "x"} and "someone-else" in hooks  # the rest kept
    server, (hook,) = config["mcpServers"]["agents_memory_ledger"], hooks["agents-memory-ledger-recall"]["PreInvocation"]
    assert server["args"][-4:] == ["--agent", "antigravity", "--data-dir", str(data)]
    assert hook["command"].startswith(f"{sys.executable} -m agents_memory_ledger.adapters.antigravity ")
    (after,) = hooks["agents-memory-ledger-recall"]["PostToolUse"]  # in a group with a matcher, as the events of tools have it
    assert after["hooks"] == [{**hook, "timeout": 5}]
    heard = {tool for tool in (*antigravity.TOOLS, "read_file", "search_web", "manage_task", "run_command_x") if re.search(after["matcher"], tool)}
    assert heard == {*antigravity.TOOLS} and all(re.fullmatch(after["matcher"], tool) for tool in heard)
    assert (home / "hooks.json.agents-memory-ledger.bak").is_file() and install.installed(data)["antigravity"] == str(home)
    once = (home / "hooks.json").read_bytes()
    install.install_antigravity(data, home)
    assert (home / "hooks.json").read_bytes() == once  # installing again changes nothing

    hooks["agents-memory-ledger-recall"]["PreInvocation"][0]["command"] = "python scripts/antigravity_memory_hook.py"
    (home / "hooks.json").write_text(json.dumps(hooks), encoding="utf-8")  # an older hook of its own
    assert install.antigravity_status(data, home)["hook"] == "differs"
    found = doctor.examine(data, tmp_path / "no-codex", tmp_path / "no-hermes", fix=True)
    assert "antigravity" in found["repaired"] and install.antigravity_status(data, home)["hook"] == "installed"

    # as the version before the hook after a tool left it: it works, and there is an update
    older = {"someone-else": {}, "agents-memory-ledger-recall": {"PreInvocation": [{**after["hooks"][0], "timeout": 10}]}}
    (home / "hooks.json").write_text(json.dumps(older), encoding="utf-8")
    assert install.antigravity_status(data, home)["hook"] == "outdated"
    ours = lambda report: [f for f in report["findings"] if f["check"] == "antigravity"]
    finding, = ours(doctor.examine(data, tmp_path / "no-codex", tmp_path / "no-hermes"))
    assert finding["level"] == "warning" and "works as before" in finding["message"] and "agents install antigravity" in finding["fix"]
    found = doctor.examine(data, tmp_path / "no-codex", tmp_path / "no-hermes", fix=True)
    assert "antigravity" in found["repaired"] and ours(found) == [] and install.antigravity_status(data, home)["hook"] == "installed"
    (home / "hooks.json").write_text(json.dumps(older), encoding="utf-8")
    assert install.remove_antigravity(data, home)["hook"] == "missing" and json.loads((home / "hooks.json").read_text(encoding="utf-8")) == {"someone-else": {}}
    install.install_antigravity(data, home)

    removed = install.remove_antigravity(data, home)
    assert removed["mcp_server"] == removed["hook"] == "missing" == install.antigravity_status(data, home)["hook"]
    assert json.loads((home / "mcp_config.json").read_text(encoding="utf-8")) == {"mcpServers": {"other": {"command": "x"}}}
    assert "antigravity" not in install.installed(data)
    with pytest.raises(ValueError):  # a command line its hook would run split at the space
        install.antigravity_entries(tmp_path / "with space")
    # the default one has a space on macOS (Application Support): the hook is not told it, and finds it
    monkeypatch.setattr("agents_memory_ledger.adapters.hosts.antigravity.default_data_dir", lambda: tmp_path / "with space")
    monkeypatch.delenv("AGENTS_MEMORY_LEDGER_DIR", raising=False)
    server, hook = install.antigravity_entries(tmp_path / "with space")
    assert hook["PreInvocation"][0]["command"].endswith(" --agent antigravity") and server["args"][-1] == str(tmp_path / "with space")
    monkeypatch.setenv("AGENTS_MEMORY_LEDGER_DIR", str(tmp_path / "with space"))  # known to this shell alone
    with pytest.raises(ValueError):
        install.antigravity_entries(tmp_path / "with space")
    monkeypatch.delenv("AGENTS_MEMORY_LEDGER_DIR")

    assert main(["agents", "install", "antigravity", "--antigravity-home", str(home), "--data-dir", str(data)]) == 0
    capsys.readouterr()
    assert main(["agents", "list", "--antigravity-home", str(home), "--data-dir", str(data), "--codex-home",
                 str(tmp_path / "c"), "--hermes-home", str(tmp_path / "h")]) == 0
    assert json.loads(capsys.readouterr().out)["antigravity"]["hook"] == "installed"
