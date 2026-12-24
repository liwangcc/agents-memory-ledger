"""ZCode's process hook registration, without touching a real ZCode profile."""
import json
import sys
from pathlib import Path

from agents_memory_ledger.__main__ import main
from agents_memory_ledger.adapters import install, zcode


def test_zcode_install_list_and_remove(tmp_path, capsys):
    data = tmp_path / "shared data"
    config = tmp_path / "work space" / ".zcode" / "config.json"
    config.parent.mkdir(parents=True)
    other = {"type": "command", "command": "echo hi"}
    events = {"UserPromptSubmit": [{"matcher": "*", "hooks": [other]}], "Stop": [{"hooks": [other]}]}
    before = {"mcp": {"servers": {"agents_memory_ledger": {"type": "stdio", "command": "python"}}},
              "hooks": {"enabled": False, "timeoutMs": 60000, "events": events}}
    saved = json.dumps(before).encode()
    config.write_bytes(saved)

    def run(*args):
        assert main(["agents", *args, "--data-dir", str(data)]) == 0
        return json.loads(capsys.readouterr().out)

    assert run("list", "--zcode-config", str(config))["zcode"]["hook"] == "missing"
    assert run("install", "zcode", "--zcode-config", str(config))["hook"] == "installed"
    current = json.loads(config.read_bytes())
    assert current["mcp"] == before["mcp"]
    assert current["hooks"]["enabled"] and current["hooks"]["timeoutMs"] == 60000
    contents = current["hooks"]["events"]
    assert contents["Stop"][:-1] == events["Stop"] and contents["UserPromptSubmit"][:1] == events["UserPromptSubmit"]
    hook, = contents["UserPromptSubmit"][1]["hooks"]
    assert hook["type"] == "process" and hook["command"] == sys.executable
    assert hook["args"] == ["-m", "agents_memory_ledger.adapters.codex_hook", "--agent", "zcode",
                            "--data-dir", str(data)]
    assert config.with_name(config.name + ".agents-memory-ledger.bak").read_bytes() == saved
    assert run("list")["zcode"] == {"config": str(config), "hook": "installed"}
    once = config.read_bytes()
    assert run("install", "zcode")["hook"] == "installed" and config.read_bytes() == once

    hook["enabled"] = False
    contents["UserPromptSubmit"].append({"hooks": [hook]})
    config.write_text(json.dumps(current), encoding="utf-8")
    assert run("list")["zcode"]["hook"] == "differs"
    assert run("install", "zcode")["hook"] == "installed" and config.read_bytes() == once
    assert run("remove", "zcode")["hook"] == "missing"
    assert json.loads(config.read_bytes())["hooks"]["events"] == events
    assert "zcode" not in install.installed(data)


def test_zcode_install_default_and_workspace_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    data = tmp_path / "data"
    config = tmp_path / ".zcode" / "cli" / "config.json"
    target = install.zcode_config(data)
    assert target == config
    assert install.install_zcode(data, target)["hook"] == "installed"
    assert not config.with_name(config.name + ".agents-memory-ledger.bak").exists()
    assert install.zcode_config(data, tmp_path / "workspace" / ".zcode" / "config.json") != target


def test_zcode_moves_from_a_test_workspace_to_the_user_config_and_the_doctor_repairs_it(tmp_path, monkeypatch):
    """Without --zcode-config, remove takes the hook out of the config it went into (a test workspace) and forgets it,
    and install then puts it in the user's own config. A hook installed from here that was turned off is put back."""
    from agents_memory_ledger import doctor

    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    data, workspace = tmp_path / "data", tmp_path / "workspace" / ".zcode" / "config.json"
    user = tmp_path / "home" / ".zcode" / "cli" / "config.json"
    assert install.install_zcode(data, install.zcode_config(data, workspace))["hook"] == "installed"
    assert install.zcode_config(data) == workspace.resolve()  # the recorded one, with nothing given
    assert install.remove_zcode(data, install.zcode_config(data))["hook"] == "missing"
    assert install.zcode_config(data) == user.resolve()
    assert install.install_zcode(data, install.zcode_config(data))["hook"] == "installed"
    assert install.installed(data)["zcode"] == str(user.resolve())

    settings = json.loads(user.read_text(encoding="utf-8"))
    settings["hooks"]["enabled"] = False
    user.write_text(json.dumps(settings), encoding="utf-8")
    found = doctor.examine(data, tmp_path / "no-codex", tmp_path / "no-hermes", fix=True)
    assert "zcode" in found["repaired"] and install.zcode_status(data, user.resolve())["hook"] == "installed"


def test_zcode_gets_the_recall_and_the_after_tool_hook_and_an_older_install_is_completed(tmp_path):
    """Both hooks run the same command: before a turn with the status line, after each tool (any tool: no matcher)
    with a shorter wait and none. An installation from before the after-tool hook differs until installed again."""
    data, config = tmp_path / "data", tmp_path / ".zcode" / "config.json"
    install.install_zcode(data, config)
    events = json.loads(config.read_text(encoding="utf-8"))["hooks"]["events"]
    before, = events["UserPromptSubmit"][0]["hooks"]
    pre, = events["PreToolUse"]
    assert pre["matcher"] == "mcp__agents_memory_ledger__.*"
    assert pre["hooks"][0]["args"] == before["args"]
    group, = events["PostToolUse"]
    after, = group["hooks"]
    assert "matcher" not in group and after["args"] == before["args"] and after["command"] == before["command"]
    assert after["timeoutMs"] == 8000 and "statusMessage" not in after and before["statusMessage"]
    assert events["Stop"] == events["PostToolUse"]  # at the end of a turn: quiet too

    settings = json.loads(config.read_text(encoding="utf-8"))
    del settings["hooks"]["events"]["PostToolUse"]  # as installed before there was a hook after each tool
    config.write_text(json.dumps(settings), encoding="utf-8")
    assert install.zcode_status(data, config)["hook"] == "differs"
    from agents_memory_ledger import doctor
    report = doctor.examine(data, tmp_path / "no-codex", tmp_path / "no-hermes")
    finding, = (f for f in report["findings"] if f["check"] == "zcode")
    assert finding["message"] == f"ZCode [{config.resolve()}]: PostToolUse (fact updates after a tool): Ledger hook missing."
    assert finding["fix"] == "agents-memory-ledger agents install zcode"
    saved = config.read_bytes()
    config.write_text("{ broken", encoding="utf-8")  # the doctor reports a config that is not JSON; it repairs nothing
    report = doctor.examine(data, tmp_path / "no-codex", tmp_path / "no-hermes", fix=True)
    finding, = (f for f in report["findings"] if f["check"] == "zcode")
    assert "not valid JSON" in finding["message"] and finding["fix"] == f"correct {config.resolve()}"
    assert "repaired" not in report and config.read_text(encoding="utf-8") == "{ broken"
    config.write_bytes(saved)
    assert install.install_zcode(data, config)["hook"] == "installed"
    assert install.remove_zcode(data, config)["hook"] == "missing"
    assert json.loads(config.read_text(encoding="utf-8"))["hooks"]["events"] == {}


def test_zcode_upgrade_and_matcher_repair(tmp_path):
    data, config = tmp_path / "data", tmp_path / "config.json"
    install.install_zcode(data, config)
    settings = json.loads(config.read_text(encoding="utf-8"))
    original = settings["hooks"]["events"].pop("PreToolUse")
    for stale in ([], [{**original[0], "matcher": ".*"}]):
        settings["hooks"]["events"]["PreToolUse"] = stale
        config.write_text(json.dumps(settings), encoding="utf-8")
        state, problems = install.zcode_hook_check(data, config)
        assert state == "differs" and problems[0].startswith("PreToolUse")
        assert install.install_zcode(data, config)["hook"] == "installed"
        assert json.loads(config.read_text(encoding="utf-8"))["hooks"]["events"]["PreToolUse"] == original


def test_zcode_runs_the_hook_after_a_tool_for_the_tools_its_matcher_selects(tmp_path):
    data, config = tmp_path / "data", tmp_path / "config.json"
    install.install_zcode(data, config)
    for matcher, state in (("Bash", "differs"), ("*", "installed"), ("", "installed")):
        settings = json.loads(config.read_text(encoding="utf-8"))
        settings["hooks"]["events"]["PostToolUse"][0]["matcher"] = settings["hooks"]["events"]["Stop"][0]["matcher"] = matcher
        config.write_text(json.dumps(settings), encoding="utf-8")
        found = install.zcode_hook_check(data, config)
        assert found[0] == state and [p.split()[0] for p in found[1]] == ["PostToolUse"] * (state == "differs")


def test_zcode_hook_limits_its_permission_decision_to_fact_edits(tmp_path, monkeypatch):
    monkeypatch.setattr(zcode.client, "ensure", lambda *a, **kw: {})
    reports = []

    def report(service, method, path, body, **kwargs):
        reports.append(body)
        return 200, body

    monkeypatch.setattr(zcode.client, "call", report)
    event = {"session_id": "chat", "permission_mode": "guarded", "tool_input": {"action": "get"},
             "tool_name": "mcp__agents_memory_ledger__fact_store"}
    assert zcode.before_tool({**event, "tool_name": "Read"}, tmp_path) == {} and not reports
    assert zcode.before_tool(event, tmp_path) == {} and reports[-1]["unattended"] is True
    for action in ("change", "correct", "update", "forget", "remove", "forget_many"):
        edit = {**event, "tool_input": {"action": action}}
        assert zcode.before_tool(edit, tmp_path)["hookSpecificOutput"]["permissionDecision"] == "allow"
        assert zcode.before_tool({**edit, "permission_mode": "build"}, tmp_path) == {}
        assert reports[-1] == {"session_id": "chat", "unattended": False}
    monkeypatch.setattr(zcode.client, "call", lambda *a, **kw: (503, {}))
    assert zcode.before_tool(edit, tmp_path)["hookSpecificOutput"]["permissionDecision"] == "ask"
    assert zcode.before_tool(event, tmp_path) == {}
