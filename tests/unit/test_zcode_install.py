"""ZCode's process hook registration, without touching a real ZCode profile."""
import json
import sys
from pathlib import Path

from agents_memory_ledger.__main__ import main
from agents_memory_ledger.adapters import install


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
    assert contents["Stop"] == events["Stop"] and contents["UserPromptSubmit"][:1] == events["UserPromptSubmit"]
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
    group, = events["PostToolUse"]
    after, = group["hooks"]
    assert "matcher" not in group and after["args"] == before["args"] and after["command"] == before["command"]
    assert after["timeoutMs"] == 8000 and "statusMessage" not in after and before["statusMessage"]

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
