"""Registering and removing the adapters, in temporary stand-ins for Codex's and Hermes' settings directories."""
import json
import sys
import tomllib
from pathlib import Path

import pytest

from agents_memory_ledger.__main__ import main
from agents_memory_ledger.adapters import install

PACKAGE = Path(install.__file__).resolve().parent.parent
CODEX_BEFORE = """model = "some-model"

[mcp_servers.hermes_shared_memory]
command = "python"
args = ["server.py"]

[features]
hooks = true
"""
OTHER_HOOK = {"type": "command", "command": "echo hello"}


def codex(home) -> tuple[dict, dict]:
    return (tomllib.loads((home / "config.toml").read_text(encoding="utf-8")),
            json.loads((home / "hooks.json").read_text(encoding="utf-8")))


def test_codex_install_repair_and_remove(tmp_path):
    home, data = tmp_path / "codex", tmp_path / "data"
    home.mkdir()
    (home / "config.toml").write_text(CODEX_BEFORE, encoding="utf-8")
    (home / "hooks.json").write_text(json.dumps({"hooks": {"UserPromptSubmit": [{"hooks": [OTHER_HOOK]}],
                                                           "Stop": [{"hooks": [OTHER_HOOK]}]}}), encoding="utf-8")
    assert install.codex_status(data, home) == {"home": str(home), "mcp_server": "missing", "hook": False,
                                                "older_bridge_registered": True}

    installed = install.install_codex(data, home)
    assert installed["mcp_server"] == "installed" and installed["hook"] and installed["older_bridge_registered"]
    config, hooks = codex(home)
    assert config["mcp_servers"]["agents_memory_ledger"] == {
        "command": sys.executable, "tool_timeout_sec": 115, "default_tools_approval_mode": "approve",
        "args": ["-m", "agents_memory_ledger.adapters.mcp", "--agent", "codex", "--data-dir", str(data)]}
    assert config["model"] == "some-model" and config["features"] == {"hooks": True}
    assert config["mcp_servers"]["hermes_shared_memory"] == {"command": "python", "args": ["server.py"]}
    prompt_hook = {"type": "command", "timeout": 8, "statusMessage": "Recalling shared memory",
                   "command": f"{sys.executable} -m agents_memory_ledger.adapters.codex_hook --agent codex --data-dir {data}"}
    assert hooks["hooks"]["UserPromptSubmit"] == [{"hooks": [OTHER_HOOK]}, {"hooks": [prompt_hook]}]
    assert hooks["hooks"]["PostToolUse"] == [{"hooks": [install.AFTER_TOOL]}]
    assert install.AFTER_TOOL["input"] == {"session_id": "${session_id}", "turn_id": "${turn_id}"}
    # before a memory tool only (Codex's name for it: mcp__<server>__<tool>), with fields every PreToolUse event has
    before = install.codex_hooks(data)["PreToolUse"]
    assert hooks["hooks"]["PreToolUse"] == [{"matcher": "^mcp__agents_memory_ledger__", "hooks": [before]}]
    assert before["type"] == "command" and "--agent codex" in before["command"]
    assert hooks["hooks"]["Stop"] == [{"hooks": [OTHER_HOOK]}]
    assert (home / "config.toml.agents-memory-ledger.bak").read_text(encoding="utf-8") == CODEX_BEFORE

    once = [(home / name).read_bytes() for name in ("config.toml", "hooks.json")]
    install.install_codex(data, home)  # again: nothing changes
    assert [(home / name).read_bytes() for name in ("config.toml", "hooks.json")] == once

    # older installations (the before-turn hook as mcp_tool, before the after-tool hook and the turn ids): incomplete
    # until repaired, and the repair leaves one hook of ours per event
    older = {**install.HOOK, "input": {"prompt": "${prompt}", "session_id": "${session_id}"}}
    older_after = {**install.AFTER_TOOL, "input": {"session_id": "${session_id}"}}
    (home / "hooks.json").write_text(json.dumps({"hooks": {"UserPromptSubmit": [{"hooks": [older]}, {"hooks": [install.HOOK]}],
                                                           "PostToolUse": [{"hooks": [older_after]}]}}), encoding="utf-8")
    assert not install.codex_status(data, home)["hook"]
    assert install.install_codex(data, home)["hook"]
    assert codex(home)[1]["hooks"]["UserPromptSubmit"] == [{"hooks": [prompt_hook]}]
    assert codex(home)[1]["hooks"]["PostToolUse"] == [{"hooks": [install.AFTER_TOOL]}]
    # the installation before the PreToolUse hook: incomplete until repaired too
    hooks = codex(home)[1]
    del hooks["hooks"]["PreToolUse"]
    (home / "hooks.json").write_text(json.dumps(hooks), encoding="utf-8")
    assert not install.codex_status(data, home)["hook"]
    assert install.install_codex(data, home)["hook"] and len(codex(home)[1]["hooks"]["PreToolUse"]) == 1
    # Both trusted command hooks also install for paths containing spaces.
    spaced = tmp_path / "my data"
    assert install.codex_hooks(spaced)["UserPromptSubmit"]["type"] == "command"
    assert install.install_codex(spaced, home)["hook"]
    assert codex(home)[1]["hooks"]["UserPromptSubmit"] == [{"hooks": [install.codex_hooks(spaced)["UserPromptSubmit"]]}]
    install.install_codex(data, home)

    # another tool rewrote the settings without our entries: the same command puts them back
    (home / "config.toml").write_text(CODEX_BEFORE, encoding="utf-8")
    (home / "hooks.json").write_text("{}", encoding="utf-8")
    assert install.codex_status(data, home)["mcp_server"] == "missing"
    assert install.install_codex(data, home)["mcp_server"] == "installed"
    assert install.codex_status(tmp_path / "another-data", home)["mcp_server"] == "differs"

    removed = install.remove_codex(data, home)
    assert removed["mcp_server"] == "missing" and not removed["hook"]
    config, hooks = codex(home)
    assert set(config["mcp_servers"]) == {"hermes_shared_memory"} and config["features"] == {"hooks": True}
    assert hooks["hooks"]["UserPromptSubmit"] == [] and hooks["hooks"]["PostToolUse"] == []
    assert hooks["hooks"]["PreToolUse"] == []


def test_codex_install_into_an_empty_home(tmp_path):
    home = tmp_path / "codex"
    assert install.install_codex(tmp_path / "data", home)["mcp_server"] == "installed"
    install.remove_codex(tmp_path / "data", home)
    assert (home / "config.toml").read_text(encoding="utf-8") == ""


def test_hermes_install_and_remove(tmp_path):
    home, data = tmp_path / "hermes", tmp_path / "data"
    home.mkdir()
    (home / "config.yaml").write_text("model: x\nmemory:\n  enabled: true\n  provider: holographic-semantic\n",
                                      encoding="utf-8")
    assert install.hermes_status(data, home) == {"home": str(home), "plugin": "missing", "tools": "mcp",
                                                 "active_provider": "holographic-semantic", "mcp_server": "missing"}
    installed = install.install_hermes(data, home)
    assert installed["plugin"] == "installed"
    assert installed["rollback"] == f"with HERMES_HOME set to {home}, run hermes config set memory.provider holographic-semantic"
    plugin = home / "plugins" / "agents-memory-ledger"
    assert json.loads((plugin / "location.json").read_text(encoding="utf-8")) == {
        "data_dir": str(data), "command": [sys.executable, "-m", "agents_memory_ledger"], "tools": "mcp"}
    assert (plugin / "am" / "client.py").read_bytes() == (PACKAGE / "client.py").read_bytes()
    assert (home / "config.yaml").read_text(encoding="utf-8").endswith("provider: holographic-semantic\n")  # untouched

    (plugin / "am" / "client.py").write_text("# an older copy\n", encoding="utf-8")
    assert install.hermes_status(data, home)["plugin"] == "differs"
    assert install.install_hermes(data, home)["plugin"] == "installed"  # repairs

    assert install.remove_hermes(data, home)["plugin"] == "missing" and not plugin.exists()
    (plugin / "keep").mkdir(parents=True)  # something else under that name: neither replaced nor removed
    for change in (install.install_hermes, install.remove_hermes):
        with pytest.raises(RuntimeError):
            change(data, home)
    assert (plugin / "keep").is_dir()


def test_agents_command(tmp_path, capsys):
    zcode = tmp_path / "home" / ".zcode" / "cli" / "config.json"  # where ZCode keeps a user's own config
    homes = ["--codex-home", str(tmp_path / "codex"), "--hermes-home", str(tmp_path / "hermes"),
             "--opencode-home", str(tmp_path / "opencode"), "--dsh-home", str(tmp_path / "dsh"),
             "--zcode-config", str(zcode), "--claude-home", str(tmp_path / "claude"), "--data-dir", str(tmp_path / "data"),
             "--antigravity-home", str(tmp_path / "antigravity")]
    assert main(["agents", "install", "codex", *homes]) == 0
    assert "own_memory" not in json.loads(capsys.readouterr().out)  # Codex's memories are off unless turned on
    assert main(["agents", "install", "hermes", *homes]) == 0
    # Hermes' own MEMORY.md and USER.md stay on beside a provider: said where it is installed
    assert "memory.memory_enabled false" in json.loads(capsys.readouterr().out)["own_memory"]
    assert main(["agents", "list", *homes]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["codex"]["mcp_server"] == "installed" and listed["hermes"]["plugin"] == "installed"
    assert listed["connected"] == []
    # no agent named: every agent whose settings directory is here, with what is left for each to do
    (tmp_path / "opencode").mkdir()
    (tmp_path / "claude").mkdir()
    assert main(["agents", "install", *homes]) == 0
    found = json.loads(capsys.readouterr().out)
    assert found["codex"]["mcp_server"] == "installed" and found["hermes"]["plugin"] == "installed"
    assert found["opencode"]["plugin"] == "installed" and found["dsh"] == found["zcode"] == "not found"
    assert found["claude-code"]["events"] == dict.fromkeys(("UserPromptSubmit", "PreToolUse", "PostToolUse"), "installed")
    (tmp_path / "home" / ".zcode").mkdir(parents=True)  # ZCode has run here: its user config is set up too
    assert main(["agents", "install", *homes]) == 0
    assert json.loads(capsys.readouterr().out)["zcode"]["hook"] == "installed" and zcode.is_file()
    assert "restart Hermes" in found["hermes"]["next"]
    assert main(["agents", "remove", *homes]) == 1  # which agent?


def test_opencode_install_repair_and_remove(tmp_path, capsys, monkeypatch):
    """The plugin directory in OpenCode's plugins, with where the data directory and the MCP server's Python are; the
    plugin registers the MCP server, so OpenCode's own settings are not written. Another directory under the name is
    left alone. The doctor repairs a plugin installed from here that went missing."""
    from agents_memory_ledger import doctor

    home, data = tmp_path / "opencode", tmp_path / "data"
    target = home / "plugins" / "agents-memory-ledger"
    assert install.opencode_status(data, home) == {"home": str(home), "plugin": "missing"}
    assert install.install_opencode(data, home)["plugin"] == "installed"
    assert sorted(path.name for path in target.iterdir()) == ["package.json", "server.js", "settings.json"]
    assert json.loads((target / "settings.json").read_text(encoding="utf-8")) == {
        "data_dir": str(data), "python": sys.executable}
    assert (target / "server.js").read_bytes() == (PACKAGE / "adapters" / "opencode_plugin" / "server.js").read_bytes()
    assert install.installed(data)["opencode"] == str(home) and not (home / "opencode.json").exists()
    once = {path.name: path.read_bytes() for path in target.iterdir()}
    install.install_opencode(data, home)  # again: nothing changes
    assert {path.name: path.read_bytes() for path in target.iterdir()} == once
    assert install.opencode_status(tmp_path / "other-data", home)["plugin"] == "differs"

    (target / "server.js").unlink()
    found = doctor.examine(data, tmp_path / "no-codex", tmp_path / "no-hermes", fix=True)
    assert "opencode" in found["repaired"] and install.opencode_status(data, home)["plugin"] == "installed"

    assert install.remove_opencode(data, home)["plugin"] == "missing" and not target.exists()
    assert "opencode" not in install.installed(data)
    target.mkdir(parents=True)
    (target / "package.json").write_text('{"name": "something-else"}', encoding="utf-8")
    with pytest.raises(RuntimeError):
        install.install_opencode(data, home)
    with pytest.raises(RuntimeError):
        install.remove_opencode(data, home)

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    assert install.opencode_home() == tmp_path / "xdg" / "opencode"
    assert main(["agents", "install", "opencode", "--data-dir", str(data)]) == 0
    capsys.readouterr()
    assert main(["agents", "list", "--data-dir", str(data), "--codex-home", str(tmp_path / "c"),
                 "--hermes-home", str(tmp_path / "h")]) == 0
    assert json.loads(capsys.readouterr().out)["opencode"]["plugin"] == "installed"


def test_the_older_bridge_is_removed_on_request(tmp_path, capsys):
    home, data = tmp_path / "codex", tmp_path / "data"
    home.mkdir()
    (home / "config.toml").write_text(CODEX_BEFORE, encoding="utf-8")
    bridge_hook = {**install.HOOK, "server": "hermes_shared_memory"}
    (home / "hooks.json").write_text(json.dumps({"hooks": {"UserPromptSubmit": [{"hooks": [bridge_hook, OTHER_HOOK]}]}}),
                                     encoding="utf-8")
    install.install_codex(data, home)
    arguments = ["--codex-home", str(home), "--hermes-home", str(tmp_path / "hermes"), "--data-dir", str(data)]
    assert main(["agents", "install", "bridge", *arguments]) == 1  # it can only be removed
    assert main(["agents", "remove", "bridge", *arguments]) == 0
    config, hooks = codex(home)
    assert set(config["mcp_servers"]) == {"agents_memory_ledger"} and config["features"] == {"hooks": True}
    assert hooks["hooks"]["UserPromptSubmit"] == [{"hooks": [OTHER_HOOK]}, {"hooks": [install.codex_hooks(data)[
        "UserPromptSubmit"]]}]
    assert "hermes_shared_memory" in (home / "config.toml.agents-memory-ledger.bak").read_text(encoding="utf-8")


def test_hermes_gets_the_tools_from_the_mcp_server_or_from_the_plugin(tmp_path):
    """By default Hermes gets the memory tools from the MCP server, which any Hermes can carry an approval for:
    the lines for its config.yaml are written beside the data, the file itself is only read. --tools plugin is
    the provider's own tools, for a Hermes that hands approved arguments back; repairing keeps the choice."""
    home, data = tmp_path / "hermes", tmp_path / "data"
    home.mkdir()
    config = home / "config.yaml"
    base = "model: x\nmemory:\n  provider: agents-memory-ledger\n"
    config.write_text(base, encoding="utf-8")
    before = config.read_bytes()
    installed = install.install_hermes(data, home)
    snippet = data / install.SNIPPET
    assert (installed["tools"], installed["mcp_server"]) == ("mcp", "missing") and config.read_bytes() == before
    assert str(snippet) in installed["next"] and "restart Hermes" in installed["next"]
    assert "config set memory.provider" not in installed["next"]  # already the provider
    lines = snippet.read_text(encoding="utf-8")
    assert lines.startswith("mcp_servers:\n  agents_memory_ledger:\n    command: ") and '"--agent", "hermes"' in lines
    assert json.dumps(str(data)) in lines and '"--approval-seconds", "280"' in lines
    assert 'exclude: ["prefetch_for_prompt", "updates_after_tool"]' in lines  # the Codex hooks' tools

    # pasted in, beside a server that was there, in the two ways YAML writes a mapping
    theirs = "mcp_servers:\n    files:   # theirs\n        command: npx\n"
    ours = "".join("  " + line + "\n" for line in lines.splitlines()[1:])
    config.write_text(base + theirs + ours + "other: 1\n", encoding="utf-8")
    assert install.hermes_status(data, home)["mcp_server"] == "installed"
    assert install.install_hermes(data, home)["next"] == "restart Hermes."
    config.write_text(base + theirs + "    agents_memory_ledger: {command: python, args: [-m, something_else]}\n",
                      encoding="utf-8")
    assert install.hermes_status(data, home)["mcp_server"] == "differs"
    assert "replace the entry already there" in install.install_hermes(data, home)["next"]
    config.write_text(base + "plugins:\n  agents_memory_ledger:\n    command: x\n", encoding="utf-8")
    assert install.hermes_status(data, home)["mcp_server"] == "missing"  # that name under another key is not it

    by_plugin = install.install_hermes(data, home, tools="plugin")
    assert by_plugin["tools"] == "plugin" and not snippet.exists() and "approved_args" in by_plugin["approvals"]
    assert install.install_hermes(data, home)["tools"] == "plugin"  # a repair keeps the choice
    config.write_text(base + theirs + ours, encoding="utf-8")
    assert "twice" in install.install_hermes(data, home)["next"]
    older = home / "plugins" / "agents-memory-ledger" / "location.json"  # an installation from before there was a choice
    older.write_text(json.dumps({"data_dir": str(data), "command": [sys.executable, "-m", "agents_memory_ledger"]}), encoding="utf-8")
    assert install.hermes_status(data, home)["tools"] == "plugin" and install.hermes_status(data, home)["plugin"] == "differs"
    with pytest.raises(ValueError):
        install.install_hermes(data, home, tools="both")
    left = install.remove_hermes(data, home)
    assert left["plugin"] == "missing" and "mcp_servers" in left["next"] and config.read_text(encoding="utf-8").endswith(ours)


def test_hermes_mcp_status_only_recognizes_direct_servers(tmp_path):
    home, data = tmp_path / "hermes", tmp_path / "data"
    install.install_hermes(data, home)
    config = home / "config.yaml"
    lines = install.hermes_snippet(data).splitlines(keepends=True)
    # An entry pasted at the wrong indentation can still be valid YAML, just not a server.
    config.write_text(lines[0] + "  files:\n    env:\n" + "".join("    " + line for line in lines[1:]),
                      encoding="utf-8")
    assert install.hermes_status(data, home)["mcp_server"] == "missing"
    config.write_text(lines[0] + "  files:\n    agents_memory_ledger: {command: other}\n" + "".join(lines[1:]),
                      encoding="utf-8")
    assert install.hermes_status(data, home)["mcp_server"] == "installed"


def test_hermes_list_and_doctor_explain_manual_steps_for_the_selected_profile(tmp_path, capsys):
    home, data = tmp_path / "hermes-profile", tmp_path / "data"
    install.install_hermes(data, home)
    config = home / "config.yaml"
    config.write_text("mcp_servers:\n  files:\n    command: npx\n", encoding="utf-8")
    before = config.read_bytes()
    opts = ["--hermes-home", str(home), "--codex-home", str(tmp_path / "codex"), "--data-dir", str(data)]
    assert main(["agents", "list", *opts]) == 0
    listing = json.loads(capsys.readouterr().out)["hermes"]["next"]
    assert str(home) in listing and "HERMES_HOME" in listing
    assert "existing mcp_servers" in listing and "agents_memory_ledger" in listing
    main(["doctor", "--fix", *opts])
    checks = {entry["check"]: entry for entry in json.loads(capsys.readouterr().out)["findings"]}
    assert "HERMES_HOME" in checks["hermes.provider"]["fix"] and str(home) in checks["hermes.provider"]["fix"]
    assert "existing mcp_servers" in checks["hermes.tools"]["fix"]
    assert config.read_bytes() == before
    ui = (PACKAGE / "ui.html").read_text(encoding="utf-8")
    assert "只抄 agents_memory_ledger 一项，与其他服务器对齐" in ui
