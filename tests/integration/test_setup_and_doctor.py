"""setup, doctor and what the settings page calls, with stand-ins for the Codex and Hermes directories and
synthetic facts. setup starts a real service process for its round trip."""
import json
import socket
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest

import time

from agents_memory_ledger import backup, client, doctor, firstrun
from agents_memory_ledger import config as settings
from agents_memory_ledger.__main__ import main
from agents_memory_ledger.adapters import install
from agents_memory_ledger.core import Memory
from agents_memory_ledger.service import Service
from conftest import FACTS, add

SRC = Path(__file__).resolve().parents[2] / "src"
TOKEN = "synthetic-token"


@pytest.fixture
def homes(tmp_path, monkeypatch):
    """Empty stand-ins for Codex's settings directory and a Hermes profile; nothing here reads the real ones, nor
    OpenCode's, DeepSeek Harness' or ZCode's (their stand-ins are absent until a test makes them)."""
    codex, hermes = tmp_path / "codex", tmp_path / "hermes"
    codex.mkdir()
    hermes.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(codex))
    monkeypatch.setenv("HERMES_HOME", str(hermes))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("DSH_HOME", str(tmp_path / "dsh"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")  # ZCode's user config is under the home directory
    monkeypatch.setenv("PYTHONPATH", str(SRC))
    return codex, hermes


def checks(report, level):
    return sorted(f["check"] for f in report["findings"] if f["level"] == level)


def test_doctor_finds_and_repairs(tmp_path, homes, capsys):
    codex, hermes = homes
    data = tmp_path / "data"
    fresh = doctor.examine(data, codex, hermes)
    assert fresh["ok"] and checks(fresh, "warning") == ["codex", "hermes", "store"]
    assert fresh["fix"] == "agents-memory-ledger service start"

    memory = Memory(data)
    ids = [add(memory, text, keywords) for text, keywords in FACTS]
    memory.close()
    install.install_codex(data, codex)
    install.install_hermes(data, hermes)
    (hermes / "config.yaml").write_text("memory:\n  provider: holographic-semantic\n", encoding="utf-8")
    settled = doctor.examine(data, codex, hermes)
    # Hermes still uses its old provider, has not been given the memory tools' MCP server yet, and keeps its own
    # MEMORY.md and USER.md on beside any provider
    assert settled["ok"] and checks(settled, "warning") == ["hermes.memory", "hermes.provider", "hermes.tools"], settled
    assert settled["fix"] == f"with HERMES_HOME set to {hermes}, run hermes config set memory.provider agents-memory-ledger"
    (hermes / "config.yaml").write_text("memory:\n  provider: holographic-semantic\n  memory_enabled: false\n",
                                        encoding="utf-8")
    one = [f for f in doctor.examine(data, codex, hermes)["findings"] if f["check"] == "hermes.memory"]
    assert "user_profile_enabled false" in one[0]["fix"] and "memory_enabled false and" not in one[0]["fix"], one
    (hermes / "config.yaml").write_text("memory:\n  provider: holographic-semantic\n  memory_enabled: false\n"
                                        "  user_profile_enabled: false\n", encoding="utf-8")
    assert "hermes.memory" not in checks(doctor.examine(data, codex, hermes), "warning")
    (codex / "config.toml").write_text((codex / "config.toml").read_text(encoding="utf-8")
                                       + "\n[features]\nmemories = true\n", encoding="utf-8")
    on = [f for f in doctor.examine(data, codex, hermes)["findings"] if f["check"] == "codex.memories"]
    assert on and "memories = false under [features]" in on[0]["fix"], on
    (hermes / "config.yaml").write_text("memory:\n  provider: holographic-semantic\n", encoding="utf-8")

    # the search index loses its entries; the registration points at another directory; a sidecar that is not there
    with closing(sqlite3.connect(data / "memory_store.db")) as conn:
        conn.execute("INSERT INTO facts_fts(facts_fts) VALUES('delete-all')")
        conn.commit()
    install.install_codex(tmp_path / "elsewhere", codex)
    (hermes / "plugins" / "agents-memory-ledger" / "am" / "client.py").write_text("# old\n", encoding="utf-8")
    (data / "memory.toml").write_text('[models.embedding]\nmode = "local"\nurl = "http://127.0.0.1:9"\n\n[recal]\nx = 1\n',
                                      encoding="utf-8")
    broken = doctor.examine(data, codex, hermes)
    assert not broken["ok"] and checks(broken, "error") == ["codex", "hermes", "index.facts_fts", "models.embedding"]
    assert "config" in checks(broken, "warning") and broken["errors"] == 4
    assert main(["doctor", "--data-dir", str(data), "--codex-home", str(codex), "--hermes-home", str(hermes)]) == 4
    assert json.loads(capsys.readouterr().out)["errors"] == 4

    assert main(["doctor", "--fix", "--data-dir", str(data), "--codex-home", str(codex), "--hermes-home", str(hermes)]) == 4
    repaired = json.loads(capsys.readouterr().out)
    assert sorted(repaired["repaired"]) == ["codex", "hermes", "index.facts_fts"]
    assert checks(repaired, "error") == ["models.embedding"]  # nothing here can start a sidecar
    memory = Memory(data, {})
    try:
        found = memory.call("fact_store", {"action": "search", "query": "red umbrella"})
        assert [f["fact_id"] for f in found["results"]] == ids[:1]
    finally:
        memory.close()


def test_setup_from_a_hermes_profile(tmp_path, homes, capsys):
    codex, hermes = homes
    profile = Memory(hermes)  # the profile's own store, as Hermes would have left it
    for text, keywords in FACTS:
        add(profile, text, keywords)
    profile.close()
    (hermes / "config.yaml").write_text(
        "plugins:\n  hermes-memory-store:\n    prefetch_repeat_turns: 4\nmemory:\n  provider: holographic-semantic\n",
        encoding="utf-8")
    data = tmp_path / "data"
    arguments = ["--data-dir", str(data), "--codex-home", str(codex), "--hermes-home", str(hermes)]
    (tmp_path / "xdg" / "opencode").mkdir(parents=True)  # OpenCode is here too; DeepSeek Harness is not
    (tmp_path / "claude").mkdir()
    try:
        assert main(["setup", "--from-hermes", str(hermes), *arguments]) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["store"]["facts"] == len(FACTS) and report["store"]["settings_written"] == ["recall.repeat_turns"]
        assert report["agents"]["codex"]["mcp_server"] == "installed" and report["agents"]["hermes"]["plugin"] == "installed"
        assert report["agents"]["opencode"]["plugin"] == "installed" and report["agents"]["dsh"] == "not found"
        assert report["agents"]["zcode"] == "not found"
        assert report["agents"]["claude-code"]["events"] == dict.fromkeys(("UserPromptSubmit", "PreToolUse", "PostToolUse"), "installed")
        assert report["service"] == {"running": True, "facts": len(FACTS), "write_test": "stored, recalled and erased",
                                     "recalled": True, "erased": True}
        assert report["doctor"]["ok"] and report["gpu"]["device"] in ("cuda", "mps", "cpu")
        assert settings.load(data, {}).values["recall"]["repeat_turns"] == 4
        assert (hermes / "config.yaml").read_text(encoding="utf-8").endswith("provider: holographic-semantic\n")
        assert backup.stats(hermes / "memory_store.db")["tables"]["facts"] == len(FACTS)  # the source is as it was
        service = client.find(data)
        assert client.call(service, "GET", "/v1/stats")[1]["tables"]["facts"] == len(FACTS)  # the probe is gone

        assert main(["setup", "--no-write-test", *arguments]) == 0  # again: the store is kept, nothing is migrated
        again = json.loads(capsys.readouterr().out)
        assert again["store"]["facts"] == len(FACTS) and "kept" in again["store"]
        assert main(["ui", "--no-open", "--data-dir", str(data)]) == 0
        shown = json.loads(capsys.readouterr().out)
        assert shown == {"url": service["url"] + "/ui", "opened": False}  # no token unless asked for
    finally:
        client.stop(data)


def test_what_the_settings_page_calls(tmp_path, homes):
    codex, hermes = homes
    data = tmp_path / "data"
    service = Service(settings.load(data, {}), TOKEN)

    def ask(method, path, body=None):
        return service.handle(method, path, {"Authorization": f"Bearer {TOKEN}", "X-Agent-Id": "ui"},
                              b"" if body is None else json.dumps(body).encode())

    try:
        assert ask("POST", "/v1/tools/call", {"tool": "fact_store", "args": {
            "action": "add", "title": "Red umbrella", "content": FACTS[0][0], "origin": "said"}})[0] == 200
        assert ask("GET", "/v1/agents")[1]["codex"]["mcp_server"] == "missing"
        assert ask("POST", "/v1/agents/repair", {"agent": "codex"})[1]["mcp_server"] == "installed"
        assert ask("POST", "/v1/agents/repair", {"agent": "claude"})[0] == 400
        found = ask("GET", "/v1/doctor")[1]
        assert found["ok"] and "codex" not in checks(found, "warning")
        assert ask("POST", "/v1/doctor/fix", {})[0] == 200

        copied = ask("POST", "/v1/backup", {})[1]
        assert backup.stats(copied["backup"])["tables"]["facts"] == 1
        assert ask("GET", "/v1/migration")[1] == {} and isinstance(ask("GET", "/v1/logs")[1]["lines"], list)

        saved = ask("POST", "/v1/config", {"updates": {"lifecycle.idle_seconds": 120, "recall.trivial_prompts": "recall"}})
        assert saved == (200, {"written": ["lifecycle.idle_seconds", "recall.trivial_prompts"], "restart_required": True})
        assert settings.load(data, {}).values["lifecycle"]["idle_seconds"] == 120
        for refused in ({"partitions.mode": "agent"}, {"lifecycle.idle_secs": 5}, {"recall.repeat_turns": "many"}, {}):
            assert ask("POST", "/v1/config", {"updates": refused})[0] == 400
        assert "partitions" not in settings.load(data, {}).values
        assert FACTS[0][0] not in json.dumps([ask("GET", "/v1/doctor")[1], ask("GET", "/v1/logs")[1]])
    finally:
        service.close()


def test_settings_use_the_hermes_profile_registered_for_this_store(tmp_path, homes):
    _, default_home = homes
    data = tmp_path / "data"
    selected = tmp_path / "other-hermes-profile"
    install.install_hermes(data, selected, tools="plugin")
    config = selected / "config.yaml"
    config.write_text("memory:\n  provider: agents-memory-ledger\n", encoding="utf-8")
    before = config.read_bytes()
    (selected / "plugins" / "agents-memory-ledger" / "am" / "client.py").write_text("# old\n", encoding="utf-8")
    service = Service(settings.load(data, {}), TOKEN)
    headers = {"Authorization": f"Bearer {TOKEN}", "X-Agent-Id": "ui"}
    try:
        status, report = service.handle("GET", "/v1/agents", headers, b"")
        assert status == 200 and report["hermes"]["home"] == str(selected)
        status, repaired = service.handle("POST", "/v1/agents/repair", headers, b'{"agent":"hermes"}')
        assert status == 200 and repaired["plugin"] == "installed" and repaired["tools"] == "plugin"
        assert config.read_bytes() == before
        assert not (default_home / "plugins").exists()
    finally:
        service.close()


def test_a_registration_another_tool_wiped_is_put_back(tmp_path, homes):
    codex, hermes = homes
    data = tmp_path / "data"
    install.install_codex(data, codex)
    install.install_hermes(data, hermes)
    # a provider switch rewrites Codex's settings from its own template; the profile's plugins are cleaned out
    (codex / "config.toml").write_text('model = "another-model"\n', encoding="utf-8")
    (codex / "hooks.json").write_text("{}", encoding="utf-8")
    import shutil
    shutil.rmtree(hermes / "plugins")
    lost = doctor.examine(data, codex, hermes)
    assert {"codex", "hermes"} <= set(checks(lost, "error")) and lost["fix"] == "agents-memory-ledger agents install codex"
    fixed = doctor.examine(data, codex, hermes, fix=True)
    assert sorted(fixed["repaired"]) == ["codex", "hermes"] and not checks(fixed, "error")
    assert install.codex_status(data, codex)["mcp_server"] == "installed"
    assert install.hermes_status(data, hermes)["plugin"] == "installed"
    install.remove_codex(data, codex)  # taken out on purpose: no longer something to repair
    assert "codex" not in checks(doctor.examine(data, codex, hermes), "error")


def test_a_saved_setting_is_shown_as_waiting_for_a_restart(tmp_path, homes):
    data = tmp_path / "data"
    service = Service(settings.load(data, {}), TOKEN)

    def ask(method, path, body=None):
        return service.handle(method, path, {"Authorization": f"Bearer {TOKEN}", "X-Agent-Id": "ui"},
                              b"" if body is None else json.dumps(body).encode())[1]

    try:
        before = ask("GET", "/v1/config")
        assert before["file"]["lifecycle"]["idle_seconds"] == 60 and not before["restart_required"]
        ask("POST", "/v1/config", {"updates": {"lifecycle.idle_seconds": 300}})
        after = ask("GET", "/v1/config")
        assert after["file"]["lifecycle"]["idle_seconds"] == 300 and after["running"]["lifecycle"]["idle_seconds"] == 60
        assert after["restart_required"]
        ask("POST", "/v1/config", {"updates": {"lifecycle.idle_seconds": 60}})  # back again: nothing left to apply
        assert not ask("GET", "/v1/config")["restart_required"]
    finally:
        service.close()


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    """What setup needs to turn semantic recall on with the stand-in sidecar: (its command, a model directory)."""
    model = tmp_path / "bge-m3"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    monkeypatch.setenv("AGENTS_MEMORY_LEDGER__MODELS__EMBEDDING__URL", f'"http://127.0.0.1:{port}"')
    return [sys.executable, str(Path(__file__).with_name("fake_sidecar.py"))], model


def test_setup_times_the_sidecar_and_sets_the_wait(tmp_path, homes, stand_in, monkeypatch, capsys):
    """A sidecar that takes longer than recall waits: the doctor says by how much, setup writes a wait that fits."""
    codex, hermes = homes
    command, model = stand_in
    data = tmp_path / "data"
    monkeypatch.setenv("FAKE_SIDECAR_DELAY", "0.6")
    try:
        with pytest.raises(ValueError, match="config.json"):
            firstrun.run(data, codex_home=codex, hermes_home=hermes, sidecar_command=command,
                         embedding_model=tmp_path / "not-there")
        assert settings.load(data, {}).values["models"]["embedding"]["mode"] == "off"  # nothing was written

        report = firstrun.run(data, codex_home=codex, hermes_home=hermes, agents=False, write_test=False,
                              sidecar_command=command, embedding_model=model, sidecar_wait=30)
        fitted = report["models"]["sidecar"]
        assert fitted["state"] == "ready" and fitted["device"] == "cpu" and fitted["loaded"] and fitted["calibrated"]
        assert 600 <= fitted["measured"]["lookup_ms"] < 1200 and fitted["measured"]["wait_ms"] == 400, report
        assert len(fitted["said"]) == 1 and "recall waits 400 ms" in fitted["said"][0]
        wait = fitted["written"]["recall.semantic_timeout_ms"]
        assert 900 <= wait <= 2000 and fitted["wait_ms"] == wait and report["doctor"]["ok"]
        assert report["models"]["semantic_recall"] == "local" and report["models"]["reranker"] is False
        written = settings.load(data, {}).values
        assert written["recall"]["semantic_timeout_ms"] == wait and written["models"]["embedding"]["mode"] == "local"
        assert written["models"]["embedding"]["command"] == command
        assert not client.find(data)  # stopped: the next client starts it with the new wait

        service = client.ensure(data)
        deadline = time.monotonic() + 20
        while client.call(service, "GET", "/v1/health")[1]["semantic"]["state"] != "ready":
            assert time.monotonic() < deadline
            time.sleep(0.2)
        again = doctor.examine(data, codex, hermes)
        assert "models.speed" not in checks(again, "warning"), again
        assert main(["config", "--data-dir", str(data), "--set", "recall.semantic_timeout_ms", "400"]) == 0
        said = json.loads(capsys.readouterr().out)
        assert said["written"] == ["recall.semantic_timeout_ms"] and said["restart_required"] is True
    finally:
        client.stop(data)


def test_setup_keeps_a_reranker_only_when_it_was_timed(tmp_path, homes, stand_in, monkeypatch):
    """On a new, empty store the reranker has nothing to read. With the probe fact of the write test it is timed
    (and what a whole turn takes at most is said); without it, it is turned off and that is said."""
    codex, hermes = homes
    command, model = stand_in

    def setup(data, **options) -> dict:
        try:
            return firstrun.run(data, codex_home=codex, hermes_home=hermes, agents=False, sidecar_command=command,
                                embedding_model=model, reranker_model=model, sidecar_wait=30, **options)
        finally:
            client.stop(data)

    probed = setup(tmp_path / "probed")
    fitted = probed["models"]["sidecar"]
    assert probed["service"]["write_test"] == "stored, recalled and erased" and fitted["calibrated"], probed
    assert fitted["measured"]["judge_facts"] == 1 and fitted["measured"]["judge_wait_ms"] == 1500
    assert fitted["written"] == {} and probed["models"]["reranker"] is True and fitted["judge_loaded"] is True
    assert any("the 1 fact the store holds" in line for line in fitted["said"])
    assert settings.load(tmp_path / "probed", {}).values["models"]["reranker"]["enabled"] is True

    unread = setup(tmp_path / "unread", write_test=False)
    fitted = unread["models"]["sidecar"]
    assert fitted["written"] == {"models.reranker.enabled": False} and unread["models"]["reranker"] is False, unread
    assert any("not timed" in line for line in fitted["said"]) and fitted["measured"]["judge_facts"] == 0
    assert any("The reranker was turned off" in step for step in unread["next"])
    assert settings.load(tmp_path / "unread", {}).values["models"]["reranker"]["enabled"] is False

    monkeypatch.setenv("FAKE_SIDECAR_JUDGE_DELAY", "2")  # one fact in 2 s: at most 10 s for a turn, too long for any wait
    slow = setup(tmp_path / "slow")
    fitted = slow["models"]["sidecar"]
    assert fitted["written"] == {"models.reranker.enabled": False} and slow["models"]["reranker"] is False, slow
    assert fitted["measured"]["judge_turn_ms"] >= 10000 and slow["models"]["semantic_recall"] == "local"


def test_setup_says_when_the_sidecar_it_was_asked_for_does_not_serve(tmp_path, homes, stand_in, capsys):
    """This Python has no torch: the sidecar this package ships exits. The store is set up; the exit code says the
    semantic recall that was asked for is not."""
    codex, hermes = homes
    _, model = stand_in
    data = tmp_path / "data"
    try:
        assert main(["setup", "--no-agents", "--data-dir", str(data), "--codex-home", str(codex), "--hermes-home",
                     str(hermes), "--semantic-python", sys.executable, "--embedding-model", str(model)]) == 4
        report = json.loads(capsys.readouterr().out)
        fitted = report["models"]["sidecar"]
        assert fitted["state"] == "failed" and fitted["loaded"] is False and fitted["calibrated"] is False, report
        assert "not serving" in fitted["problem"] and fitted["written"] == {}
        assert report["service"]["write_test"] == "stored, recalled and erased" and report["doctor"]["errors"] == 1
    finally:
        client.stop(data)


def test_setup_says_when_the_index_was_not_ready_to_be_timed(tmp_path, homes, stand_in, monkeypatch):
    codex, hermes = homes
    command, model = stand_in
    data = tmp_path / "data"
    monkeypatch.setenv("FAKE_SIDECAR_FACTS", "3")  # an index that stays three facts behind
    try:
        report = firstrun.run(data, codex_home=codex, hermes_home=hermes, agents=False, write_test=False,
                              sidecar_command=command, embedding_model=model, sidecar_wait=2)
        fitted = report["models"]["sidecar"]
        assert fitted["loaded"] and fitted["calibrated"] is False and fitted["written"] == {}, report
        assert "could not be timed" in fitted["problem"] and "still indexing: 3 of" in fitted["said"][0]
    finally:
        client.stop(data)


def test_no_answer_is_not_taken_for_an_answer(tmp_path, homes, stand_in, monkeypatch):
    """A sidecar busy building its index does not say how far it is; one that hangs does not answer a lookup.
    Neither is a whole index or a slow lookup: nothing is timed from it, nothing is set, and setup says so."""
    from agents_memory_ledger import sidecar

    codex, hermes = homes
    command, model = stand_in
    monkeypatch.setattr(sidecar, "PROBE_SECONDS", 1.0)

    def setup(data) -> dict:
        try:
            return firstrun.run(data, codex_home=codex, hermes_home=hermes, agents=False, write_test=False,
                                sidecar_command=command, embedding_model=model, sidecar_wait=2)
        finally:
            url = sidecar.address(settings.load(data))
            asked.update(sidecar.health(url)["asked"])
            client.stop(data)

    asked: dict = {}
    monkeypatch.setenv("FAKE_SIDECAR_FACTS", "3")  # three facts not indexed, and an index request that takes 3 s
    monkeypatch.setenv("FAKE_SIDECAR_SYNC_DELAY", "3")
    busy = setup(tmp_path / "busy")["models"]
    assert busy["sidecar"]["calibrated"] is False and "could not be timed" in busy["sidecar"]["problem"], busy
    assert any("still indexing: 3 of 3" in line for line in busy["sidecar"]["said"]) and busy["sidecar"]["written"] == {}
    assert busy["semantic_recall"] == "local" and "/candidates" not in asked, asked  # kept as asked for; no lookup timed

    asked.clear()
    monkeypatch.setenv("FAKE_SIDECAR_FACTS", "0")
    monkeypatch.setenv("FAKE_SIDECAR_SYNC_DELAY", "0")
    monkeypatch.setenv("FAKE_SIDECAR_DELAY", "3")  # the index is whole; a lookup gets no answer within the probe's 1 s
    hung = setup(tmp_path / "hung")["models"]
    assert hung["sidecar"]["calibrated"] is False and hung["sidecar"]["written"] == {}, hung
    assert any("was not timed" in line for line in hung["sidecar"]["said"]) and hung["semantic_recall"] == "local"
    assert settings.load(tmp_path / "hung", {}).values["models"]["embedding"]["mode"] == "local"  # not turned off


def test_setup_does_not_turn_the_reranker_off_for_a_test_that_was_not_made(tmp_path, homes, stand_in, monkeypatch):
    """The reranker's test breaks off, or is answered with an error: that is not a slow reranker. It stays as
    asked for, and setup says why it was not timed. A sidecar that cannot be used at all is said to be that."""
    codex, hermes = homes
    command, model = stand_in

    def setup(data) -> dict:
        try:
            return firstrun.run(data, codex_home=codex, hermes_home=hermes, agents=False, sidecar_command=command,
                                embedding_model=model, reranker_model=model, sidecar_wait=30)
        finally:
            client.stop(data)

    for variable, why in (("FAKE_SIDECAR_DROP", "broke off"), ("FAKE_SIDECAR_FAIL", "answered the test with an error")):
        monkeypatch.setenv(variable, "/judge")
        report = setup(tmp_path / variable)
        fitted = report["models"]["sidecar"]
        assert fitted["calibrated"] and fitted["written"] == {} and report["models"]["reranker"] is True, report
        assert any(why in line and "the reranker was not timed" in line for line in fitted["said"]), fitted["said"]
        assert "judge_ms" not in fitted["measured"] and fitted["measured"]["judge_facts"] == 1  # no time to give
        monkeypatch.delenv(variable)

    monkeypatch.setenv("FAKE_SIDECAR_HTTP10", "1")
    unusable = setup(tmp_path / "unusable")["models"]["sidecar"]
    assert unusable["loaded"] is False and unusable["state"] == "incompatible" and unusable["written"] == {}
    assert "cannot be used" in unusable["problem"] and "sidecar_server.py" in unusable["problem"], unusable


def test_doctor_says_when_the_mcp_package_is_missing(tmp_path, homes, monkeypatch):
    """Codex's memory tools and, by default, Hermes' come from the MCP server: where the mcp package is not
    installed neither agent has them, and nothing else says so."""
    codex, hermes = homes
    data = tmp_path / "data"
    there = {"mcp": True}
    real = doctor.importlib.util.find_spec
    monkeypatch.setattr(doctor.importlib.util, "find_spec",
                        lambda name, *more: (there["mcp"] or None) if name == "mcp" else real(name, *more))

    def said():
        return [f for f in doctor.examine(data, codex, hermes)["findings"] if f["check"] == "adapter.mcp"]

    there["mcp"] = False
    assert not said()  # no agent is registered: nothing needs the package
    install.install_hermes(data, hermes)
    missing = said()
    assert [f["level"] for f in missing] == ["error"] and "Hermes have no memory tools" in missing[0]["message"]
    assert missing[0]["fix"].endswith('-m pip install "mcp>=2,<3"')
    install.install_codex(data, codex)
    assert "Codex and Hermes" in said()[0]["message"]
    there["mcp"] = True
    assert not said()
    there["mcp"] = False
    install.remove_codex(data, codex)
    install.install_hermes(data, hermes, tools="plugin")  # the provider's own tools need no MCP server
    assert not said()


def test_setup_writes_dual_lora_adapters_in_one_shot(tmp_path, homes, stand_in):
    """`setup` accepts --reranker-adapter and --reminder-adapter so the full dual-LoRA stack can be configured in one
    command, while rejecting missing files or mismatched combinations before writing anything."""
    codex, hermes = homes
    command, model = stand_in
    recall_adapter = tmp_path / "recall-lora" / "adapter.safetensors"
    recall_adapter.parent.mkdir()
    recall_adapter.write_bytes(b"fake-recall-lora")
    keep_dir = tmp_path / "keep-lora"
    keep_dir.mkdir()
    (keep_dir / "adapter_model.safetensors").write_bytes(b"fake-keep-lora")
    data = tmp_path / "dual"

    with pytest.raises(ValueError, match="--reranker-model"):
        firstrun.run(data, codex_home=codex, hermes_home=hermes, agents=False, sidecar_command=command,
                     embedding_model=model, reranker_adapter=recall_adapter)
    with pytest.raises(ValueError, match="--reranker-adapter"):
        firstrun.run(data, codex_home=codex, hermes_home=hermes, agents=False, sidecar_command=command,
                     embedding_model=model, reranker_model=model, reminder_adapter=keep_dir)
    with pytest.raises(ValueError, match="adapter_model.safetensors"):
        firstrun.run(data, codex_home=codex, hermes_home=hermes, agents=False, sidecar_command=command,
                     embedding_model=model, reranker_model=model, reranker_adapter=recall_adapter,
                     reminder_adapter=tmp_path / "empty-dir")
    assert settings.load(data, {}).values["models"]["embedding"]["mode"] == "off"

    try:
        report = firstrun.run(data, codex_home=codex, hermes_home=hermes, agents=False, sidecar_command=command,
                              embedding_model=model, reranker_model=model, reranker_adapter=recall_adapter,
                              reminder_adapter=keep_dir, sidecar_wait=30)
        assert report["models"]["semantic_recall"] == "local" and report["models"]["reranker"] is True
        written = settings.load(data, {}).values["models"]
        assert written["reranker"]["model"] == str(model.resolve())
        assert written["reranker"]["adapter"] == str(recall_adapter.resolve())
        assert written["reminder"]["adapter"] == str(keep_dir.resolve())
    finally:
        client.stop(data)


def test_setup_writes_the_instinct_profile(tmp_path, homes, stand_in):
    """--reranker-profile instinct-2b-int8 writes the profile, the reminder's own Qwen3 base and a 3-second wait;
    an Instinct reminder adapter without that base is refused before anything is written."""
    command, model = stand_in
    adapter = tmp_path / "adapter-24l-e2.safetensors"
    adapter.write_bytes(b"fake-instinct-lora")
    keep_dir = tmp_path / "keep-lora"
    keep_dir.mkdir()
    (keep_dir / "adapter_model.safetensors").write_bytes(b"fake-keep-lora")
    data = tmp_path / "instinct"

    with pytest.raises(ValueError, match="--reminder-model"):
        firstrun._semantic_on(data, command, model, model, reranker_adapter=adapter, reminder_adapter=keep_dir,
                              reranker_profile="instinct-2b-int8")
    assert settings.load(data, {}).values["models"]["reranker"]["enabled"] is False

    firstrun._semantic_on(data, command, model, model, reranker_adapter=adapter, reminder_adapter=keep_dir,
                          reranker_profile="instinct-2b-int8", reminder_model=model)
    values = settings.load(data, {}).values
    assert values["models"]["reranker"]["profile"] == "instinct-2b-int8"
    assert values["models"]["reminder"]["model"] == str(model.resolve())
    assert values["recall"]["semantic_timeout_ms"] == 3000
