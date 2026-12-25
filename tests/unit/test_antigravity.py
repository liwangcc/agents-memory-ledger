"""Antigravity: its PreInvocation hook (what it sends the service and gives back) and its registration in a stand-in
for its configuration directory, with the doctor and the command line."""
import json
import sys

import pytest

from agents_memory_ledger import doctor
from agents_memory_ledger.__main__ import main
from agents_memory_ledger.adapters import antigravity, install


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
    assert sent[-1] == ("/v1/updates", {"session_id": "c-1"})
    answers["/v1/updates"] = (200, {"notice": ""})
    assert antigravity.answer({**turn, "invocationNum": 3}, tmp_path, "antigravity") == {}
    assert antigravity.answer({**turn, "conversationId": ""}, tmp_path, "antigravity") == {}
    assert antigravity.answer({**turn, "lastUserInput": "  "}, tmp_path, "antigravity") == {}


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
    assert (home / "hooks.json.agents-memory-ledger.bak").is_file() and install.installed(data)["antigravity"] == str(home)
    once = (home / "hooks.json").read_bytes()
    install.install_antigravity(data, home)
    assert (home / "hooks.json").read_bytes() == once  # installing again changes nothing

    hooks["agents-memory-ledger-recall"]["PreInvocation"][0]["command"] = "python scripts/antigravity_memory_hook.py"
    (home / "hooks.json").write_text(json.dumps(hooks), encoding="utf-8")  # an older hook of its own
    assert install.antigravity_status(data, home)["hook"] == "differs"
    found = doctor.examine(data, tmp_path / "no-codex", tmp_path / "no-hermes", fix=True)
    assert "antigravity" in found["repaired"] and install.antigravity_status(data, home)["hook"] == "installed"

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
