"""Registering and removing the adapters, in temporary stand-ins for Codex's and Hermes' settings directories."""
import json
import sqlite3
import sys
import tomllib
from pathlib import Path

import pytest

from agents_memory_ledger import doctor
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
    assert install.AFTER_TOOL["input"] == {name: f"${{{name}}}" for name in ("session_id", "turn_id", "cwd", "tool_name", "tool_input")}
    # before a memory tool only (Codex's name for it: mcp__<server>__<tool>), with fields every PreToolUse event has
    before = install.codex_hooks(data)["PreToolUse"]
    assert hooks["hooks"]["PreToolUse"] == [{"matcher": "^mcp__agents_memory_ledger__", "hooks": [before]}]
    assert before["type"] == "command" and "--agent codex" in before["command"]
    # at the end of a turn, the same command: Codex runs it beside whatever else is there
    assert hooks["hooks"]["Stop"] == [{"hooks": [OTHER_HOOK]}, {"hooks": [{k: v for k, v in prompt_hook.items() if k != "statusMessage"}]}]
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
    # and the one before the Stop hook
    hooks = codex(home)[1]
    del hooks["hooks"]["Stop"]
    (home / "hooks.json").write_text(json.dumps(hooks), encoding="utf-8")
    assert not install.codex_status(data, home)["hook"]
    assert install.install_codex(data, home)["hook"] and len(codex(home)[1]["hooks"]["Stop"]) == 1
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
    assert hooks["hooks"]["PreToolUse"] == [] and hooks["hooks"]["Stop"] == []


def test_a_reinstall_moves_no_hook_of_the_users(tmp_path):
    """Codex trusts a hook by where it stands: one behind ours that moved would not run until it is trusted again."""
    home, data = tmp_path / "codex", tmp_path / "data"
    install.install_codex(data, home)
    behind = {"matcher": "^shell$", "hooks": [{**OTHER_HOOK, "timeout": 5}]}
    hooks = codex(home)[1]
    for groups in hooks["hooks"].values():
        groups.append(behind)
    text = json.dumps(hooks, indent=2, ensure_ascii=False) + "\n"
    (home / "hooks.json").write_text(text, encoding="utf-8", newline="\n")
    install.install_codex(data, home)
    assert (home / "hooks.json").read_text(encoding="utf-8") == text
    # one of an older version is replaced where it stands, and a second one of ours goes
    hooks["hooks"]["Stop"] = [behind, {"hooks": [{**hooks["hooks"]["Stop"][0]["hooks"][0], "timeout": 3}]}, behind, hooks["hooks"]["Stop"][0]]
    (home / "hooks.json").write_text(json.dumps(hooks), encoding="utf-8")
    assert install.codex_hooks_lost(data, home) == [] and install.install_codex(data, home)["hook"]
    assert codex(home)[1]["hooks"]["Stop"] == [behind, {"hooks": [install.codex_hooks(data)["Stop"]]}, behind]
    hooks["hooks"]["Stop"] = [behind]
    (home / "hooks.json").write_text(json.dumps(hooks), encoding="utf-8")
    assert install.codex_hooks_lost(data, home) == ["Stop"]


def test_a_reinstall_keeps_our_hook_beside_the_users_in_one_group(tmp_path):
    home, data = tmp_path / "codex", tmp_path / "data"
    install.install_codex(data, home)
    hooks = codex(home)[1]
    for groups in hooks["hooks"].values():
        groups[0]["hooks"] = [*groups[0]["hooks"], OTHER_HOOK]
    text = json.dumps(hooks, indent=2, ensure_ascii=False) + "\n"
    (home / "hooks.json").write_text(text, encoding="utf-8", newline="\n")
    install.install_codex(data, home)
    assert (home / "hooks.json").read_text(encoding="utf-8") == text and install.codex_hooks_lost(data, home) == []
    ours = install.codex_hooks(data)
    hooks["hooks"]["Stop"][0]["hooks"] = [OTHER_HOOK, {**ours["Stop"], "timeout": 3}, ours["Stop"]]  # an older one of ours, and twice
    hooks["hooks"]["PreToolUse"][0]["matcher"] = "^shell$"  # theirs now: ours would run for no tool of ours
    (home / "hooks.json").write_text(json.dumps(hooks), encoding="utf-8")
    assert install.codex_hooks_lost(data, home) == ["PreToolUse"] and install.install_codex(data, home)["hook"]
    after = codex(home)[1]["hooks"]
    assert after["Stop"] == [{"hooks": [OTHER_HOOK, ours["Stop"]]}]
    assert after["PreToolUse"] == [{"matcher": "^shell$", "hooks": [OTHER_HOOK]}, {"matcher": "^mcp__agents_memory_ledger__", "hooks": [ours["PreToolUse"]]}]
    install.remove_codex(data, home)
    assert codex(home)[1]["hooks"]["Stop"] == [{"hooks": [OTHER_HOOK]}]


@pytest.mark.parametrize("stop, kept", [
    (None, []), ([], []), ([None, "a", {"hooks": None}, {"hooks": "a"}, {"hooks": ["a", OTHER_HOOK]}, OTHER_HOOK], None)])
def test_groups_of_another_shape_stay_as_they_are(tmp_path, stop, kept):
    data = tmp_path / "data"
    home, config = tmp_path / "codex", tmp_path / ".zcode" / "cli" / "config.json"
    home.mkdir(), config.parent.mkdir(parents=True)
    (home / "hooks.json").write_text(json.dumps({"hooks": {"Stop": stop}}), encoding="utf-8")
    config.write_text(json.dumps({"hooks": {"events": {"Stop": stop}}}), encoding="utf-8")
    kept = stop if kept is None else kept
    assert install.install_codex(data, home)["hook"] and install.install_zcode(data, config)["hook"] == "installed"
    assert codex(home)[1]["hooks"]["Stop"][:-1] == json.loads(config.read_text(encoding="utf-8"))["hooks"]["events"]["Stop"][:-1] == kept
    assert not [f for f in doctor.examine(data, home, tmp_path / "no-hermes")["findings"] if f["check"] in ("codex", "zcode")]
    install.remove_codex(data, home), install.remove_zcode(data, config)
    assert codex(home)[1]["hooks"]["Stop"] == json.loads(config.read_text(encoding="utf-8"))["hooks"]["events"].get("Stop", []) == kept


def test_codex_runs_a_stop_hook_whatever_its_groups_matcher_says(tmp_path):
    """Its documents: the matcher counts for the tools' events and SessionStart. Ours in such a group is there, and stays there."""
    home, data = tmp_path / "codex", tmp_path / "data"
    home.mkdir()
    install.install_codex(data, home)
    hooks = codex(home)[1]
    for event, groups in hooks["hooks"].items():
        groups[0]["matcher"] = "Bash"
    (home / "hooks.json").write_text(json.dumps(hooks), encoding="utf-8")
    assert install.codex_hooks_lost(data, home) == ["PreToolUse", "PostToolUse", "SessionStart"]
    install.install_codex(data, home)
    after = codex(home)[1]["hooks"]
    assert after["Stop"] == hooks["hooks"]["Stop"] and after["UserPromptSubmit"] == hooks["hooks"]["UserPromptSubmit"]
    assert install.codex_hooks_lost(data, home) == [] and "matcher" not in after["PostToolUse"][0]
    # one alone in a group for other tools is replaced where it stands, and a matcher for any tool is as good as none
    behind = {"matcher": "^shell$", "hooks": [OTHER_HOOK]}
    after["PostToolUse"] = [{"matcher": "Bash", "hooks": [install.AFTER_TOOL]}, behind]
    (home / "hooks.json").write_text(json.dumps({"hooks": after}), encoding="utf-8")
    install.install_codex(data, home)
    assert codex(home)[1]["hooks"]["PostToolUse"] == [{"hooks": [install.AFTER_TOOL]}, behind]
    after["PostToolUse"] = [{"matcher": ".*", "hooks": [install.AFTER_TOOL]}, behind]
    (home / "hooks.json").write_text(json.dumps({"hooks": after}), encoding="utf-8")
    assert install.codex_hooks_lost(data, home) == []
    install.install_codex(data, home)
    assert codex(home)[1]["hooks"]["PostToolUse"] == after["PostToolUse"]


def test_what_cannot_be_repaired_is_named_and_keeps_nothing_else_from_repair(tmp_path, monkeypatch, capsys):
    data, home, hermes = tmp_path / "data", tmp_path / "codex", tmp_path / "hermes"
    home.mkdir(), hermes.mkdir()
    install.install_codex(data, home), install.install_hermes(data, hermes)
    config = 'mcp_servers = { other = { command = "x" } }\n'  # a table that takes no section of ours
    (home / "config.toml").write_text(config, encoding="utf-8")
    (hermes / "plugins" / install.PLUGIN / "__init__.py").write_text("older", encoding="utf-8")
    fixed = doctor.examine(data, home, hermes, fix=True)
    assert "hermes" in fixed["repaired"] and "codex" not in fixed["repaired"] and not fixed["ok"]
    assert any(f["check"] == "codex" and "config.toml could not be changed safely" in f["message"] for f in fixed["findings"])
    assert fixed["errors"] == doctor.examine(data, home, hermes)["errors"]  # one thing is wrong, not two
    broken = lambda *_: (_ for _ in ()).throw(sqlite3.OperationalError("attempt to write a readonly database"))
    (hermes / "plugins" / install.PLUGIN / "__init__.py").write_text("older", encoding="utf-8")
    with monkeypatch.context() as patch:
        patch.setattr(install, "install_codex", broken)  # as the index's repair may, the first of them
        assert "hermes" in doctor.examine(data, home, hermes, fix=True)["repaired"]
    assert (home / "config.toml").read_text(encoding="utf-8") == config

    def locked(*_):
        raise PermissionError(13, "Permission denied", str(home / "hooks.json"))
    (home / "config.toml").unlink(), (home / "hooks.json").unlink()
    monkeypatch.setattr("os.replace", locked)
    with pytest.raises(PermissionError):
        install.install_codex(data, home)
    assert not list(home.glob("*.tmp"))


@pytest.mark.parametrize("host, name, text", [
    ("antigravity", "mcp_config.json", '{"mcpServers": null}'), ("antigravity", "hooks.json", "[1]"), ("claude-code", "settings.json", '{"hooks": 3}'),
    ("hermes", f"plugins/{install.PLUGIN}/location.json", "[]"), ("data", "agents.json", "3")])
def test_a_file_of_another_shape_keeps_no_other_from_the_check(tmp_path, host, name, text):
    data, home = tmp_path / "data", tmp_path / "codex"
    homes = {"antigravity": tmp_path / "antigravity", "claude-code": tmp_path / "claude-code", "hermes": tmp_path / "hermes", "data": data}
    for path in (home, *homes.values()):
        path.mkdir()
    install.install_codex(data, home), install.install_antigravity(data, homes["antigravity"]), install.install_hermes(data, homes["hermes"])
    install.install_claude_code(data, homes["claude-code"])
    (homes[host] / name).write_text(text, encoding="utf-8")
    (home / "hooks.json").unlink()
    found = doctor.examine(data, home, homes["hermes"], fix=True)
    assert "codex" in found["repaired"]
    told = next(f["message"] for f in found["findings"] if host in ("data", f["check"]) and f["level"] == "error") if host != "data" else ""
    assert host == "data" or "another shape than expected, or this program is at fault (" in told or name.split("/")[-1] in told


@pytest.mark.parametrize("text", ["3", "[]", "{ broken", '{"zcode": 3, "dsh": null}'])
def test_a_list_of_agents_that_is_none_is_told_of_and_kept(tmp_path, text):
    data, home = tmp_path / "data", tmp_path / "codex"
    home.mkdir()
    install.install_codex(data, home)
    (data / "agents.json").write_text(text, encoding="utf-8")
    assert [f for f in doctor.examine(data, home, tmp_path / "none")["findings"] if f["check"] == "agents" and "agents.json" in f["message"]]
    install.zcode_config(data), install.claude_home(data)  # nor do these fail on it
    install.install_codex(data, home)
    assert json.loads((data / "agents.json").read_text(encoding="utf-8")) == {"codex": str(home)}
    assert (data / "agents.json.unreadable").read_text(encoding="utf-8") == text
    told, = [f for f in doctor.examine(data, home, tmp_path / "none")["findings"] if f["check"] == "agents"]
    assert told["level"] == "warning" and "agents.json.unreadable" in told["message"]
    (data / "agents.json.unreadable").unlink()
    assert not [f for f in doctor.examine(data, home, tmp_path / "none")["findings"] if f["check"] == "agents"]


def test_an_agents_file_that_cannot_be_read_keeps_no_other_from_the_check(tmp_path, monkeypatch):
    data, home = tmp_path / "data", tmp_path / "codex"
    home.mkdir()
    homes = {agent: tmp_path / agent for agent in ("opencode", "dsh", "claude-code", "antigravity")}
    config = tmp_path / ".zcode" / "cli" / "config.json"
    for path in (*homes.values(), config.parent):
        path.mkdir(parents=True)
    install.install_codex(data, home), install.install_zcode(data, config), install.install_opencode(data, homes["opencode"])
    install.install_dsh(data, homes["dsh"]), install.install_claude_code(data, homes["claude-code"]), install.install_antigravity(data, homes["antigravity"])
    config_text = (home / "config.toml").read_text(encoding="utf-8")
    text, raw = Path.read_text, Path.read_bytes
    kept = [path for path in tmp_path.rglob("*") if path.is_file() and home not in path.parents and path.name != "agents.json" and data not in path.parents]
    no = lambda path: (_ for _ in ()).throw(PermissionError(13, "Permission denied", str(path)))
    for closed, agents in ((kept, ("opencode", "zcode", "claude-code", "antigravity")), ([data / "agents.json"], ("agents",))):
        (home / "config.toml").write_text("", encoding="utf-8")  # what is to be repaired
        with monkeypatch.context() as patch:
            patch.setattr(Path, "read_text", lambda path, *a, **k: no(path) if path in closed else text(path, *a, **k))
            patch.setattr(Path, "read_bytes", lambda path: no(path) if path in closed else raw(path))
            found = doctor.examine(data, home, tmp_path / "no-hermes", fix=True)
        told = {f["check"] for f in found["findings"] if "Permission denied" in f["message"]}
        assert set(agents) <= told, told
        if closed is kept:
            assert "codex" in found["repaired"] and (home / "config.toml").read_text(encoding="utf-8") == config_text


@pytest.mark.parametrize("wrong", ['name: "中"'.encode("gbk"), None])
def test_a_hermes_profile_that_cannot_be_read_is_told_of(tmp_path, monkeypatch, capsys, wrong):
    """And the rest of the check and of the list goes on."""
    data, hermes = tmp_path / "data", tmp_path / "hermes"
    hermes.mkdir()
    install.install_hermes(data, hermes)
    (hermes / "config.yaml").write_bytes(wrong or b"memory: {}")
    if not wrong:  # no right to read it
        read = Path.read_text
        monkeypatch.setattr(Path, "read_text", lambda path, *a, **k: read(path, *a, **k) if path.name != "config.yaml"
                            else (_ for _ in ()).throw(PermissionError(13, "Permission denied", str(path))))
    found = doctor.examine(data, tmp_path / "no-codex", hermes)
    assert [f["message"] for f in found["findings"] if f["check"] == "hermes" and "config.yaml" in f["message"]]
    homes = [part for host in ("codex-home", "zcode-config", "claude-home", "opencode-home", "dsh-home", "antigravity-home")
             for part in (f"--{host}", str(tmp_path / host))]
    main(["agents", "list", "--data-dir", str(data), "--hermes-home", str(hermes), *homes])
    assert "config.yaml" in json.loads(capsys.readouterr().out)["hermes"]["error"]


@pytest.mark.parametrize("name, wrong", [
    ("hooks.json", b'{"hooks": {},}'), ("hooks.json", "\ufeff{}".encode()), ("hooks.json", '{"a": "中"}'.encode("gbk")),
    ("hooks.json", "{}".encode("utf-16")), ("hooks.json", b"[]"), ("config.toml", b"model = "), ("config.toml", 'a = "中"'.encode("gbk")),
    ("config.toml", b"mcp_servers = []"), ("config.toml", b'mcp_servers = "x"')])
def test_a_file_that_cannot_be_read_is_named_and_left_alone(tmp_path, name, wrong):
    data = tmp_path / "data"
    home, config = tmp_path / "codex", tmp_path / ".zcode" / "cli" / "config.json"
    home.mkdir(), config.parent.mkdir(parents=True)
    install.install_codex(data, home), install.install_zcode(data, config)
    files = {home / name: wrong, **({config: wrong} if name == "hooks.json" else {})}
    for path, text in files.items():
        path.write_bytes(text)
    before = {path: path.read_bytes() for path in (home / "config.toml", home / "hooks.json", config)}
    done = install.install_found(data, {**dict.fromkeys(install.FOUND, tmp_path / "none"), "codex": home, "zcode": config})
    told = {f["check"]: f["message"] for f in doctor.examine(data, home, tmp_path / "no-hermes")["findings"]}
    for path in files:
        agent = "zcode" if path == config else "codex"
        assert str(path) in done[agent]["error"] and str(path) in told[agent]
    assert {path: path.read_bytes() for path in before} == before
    assert install.own_memory("codex", home) is None


def test_odd_features_in_codexs_config_are_none_of_ours(tmp_path):
    (tmp_path / "config.toml").write_text("features = true", encoding="utf-8")
    assert install.own_memory("codex", tmp_path) is None


def test_a_file_laid_out_otherwise_is_reported_and_left_alone(tmp_path):
    data = tmp_path / "data"
    home, config = tmp_path / "codex", tmp_path / ".zcode" / "cli" / "config.json"
    home.mkdir(), config.parent.mkdir(parents=True)
    install.install_codex(data, home), install.install_zcode(data, config)
    (home / "config.toml").write_text(CODEX_BEFORE, encoding="utf-8")
    odd = {home / "hooks.json": '{"hooks": {"Stop": {"hooks": []}}}', config: '{"hooks": {"events": [1]}}'}
    for path, text in odd.items():
        path.write_text(text, encoding="utf-8")
    homes = {**dict.fromkeys(install.FOUND, tmp_path / "none"), "codex": home, "zcode": config}
    done = install.install_found(data, homes)
    assert all(str(path) in done[agent]["error"] for agent, path in zip(("codex", "zcode"), odd))
    assert all(path.read_text(encoding="utf-8") == text for path, text in odd.items())
    assert (home / "config.toml").read_text(encoding="utf-8") == CODEX_BEFORE  # nor is the other file half of an install
    told = {f["check"]: f for f in doctor.examine(data, home, tmp_path / "no-hermes")["findings"]}
    assert all(str(path) in told[agent]["message"] and told[agent]["fix"].startswith("correct ") for agent, path in zip(("codex", "zcode"), odd))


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
    assert found["claude-code"]["events"] == dict.fromkeys(("UserPromptSubmit", "PreToolUse", "PostToolUse", "Stop", "SessionStart"), "installed")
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
