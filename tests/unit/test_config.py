"""memory.toml: defaults, what is reported, what is refused, and what reaches the engine."""
import pytest

from agents_memory_ledger import config as settings


def load(tmp_path, text="", environ=None):
    if text:
        (tmp_path / "memory.toml").write_text(text, encoding="utf-8")
    return settings.load(tmp_path, environ or {})


def test_no_file_is_the_daily_behaviour(tmp_path):
    config = load(tmp_path)
    assert config.values == settings.DEFAULTS and not config.warnings
    assert settings.engine_settings(config) == {
        "db_path": str((tmp_path / "memory_store.db").resolve()), "min_trust_threshold": 0.3,
        "prefetch_repeat_turns": 6, "prefetch_max_tokens": 0, "semantic_timeout_ms": 400, "explicit_names": 3000}


def test_the_written_defaults_read_back_the_same(tmp_path):
    config = load(tmp_path, settings.default_text())
    assert config.values == settings.DEFAULTS and not config.warnings
    # older versions wrote one shared partition into every file: it reads as before, unsaid
    older = load(tmp_path, settings.default_text() + '\n[partitions]\nmode = "shared"\ndefault = "shared"\n')
    assert older.values == settings.DEFAULTS and not older.warnings


# as older versions wrote them: the profile stood in every file, with a reranker or without
_BEFORE = ('[models.reranker]\nenabled = {on}\nmodel = "{model}"\nadapter = "{adapter}"\ncpu_strategy = "reduced"\n'
           '{profile}wide_hs = ""\n\n[models.reminder]\nenabled = false\nadapter = ""\nmodel = ""\n\n'
           '[models.decision]\nurl = ""\nmodel = ""\nkey_env = "AGENTS_MEMORY_LEDGER_DECISION_KEY"\nthreshold = 0.4\n')


def test_a_file_from_before_the_retirements_still_loads(tmp_path):
    none = load(tmp_path, _BEFORE.format(on="false", model="", adapter="", profile='profile = "standard"\n'))
    assert none.values == settings.DEFAULTS and not none.warnings  # it had no reranker: nothing changes for it
    for profile in ('profile = "standard"\n', ""):  # "": from before there were profiles
        used = load(tmp_path, _BEFORE.format(on="true", model="q", adapter="a", profile=profile))
        assert used.values == settings.DEFAULTS and used.warnings == [settings.RERANKER_RETIRED]
    # the installer's upgrade and any other `config --set` start from such a file, and leave one that names no 0.6B
    settings.write(tmp_path, {"approvals.language": "zh"})
    after = settings.load(tmp_path, {})
    assert after.values["approvals"]["language"] == "zh" and after.values["models"] == settings.DEFAULTS["models"]
    assert not after.warnings and "standard" not in after.path.read_text(encoding="utf-8")
    kept = load(tmp_path, _BEFORE.format(on="true", model="i", adapter="a", profile='profile = "instinct-2b-bf16"\n'))
    reranker = kept.values["models"]["reranker"]
    assert reranker["enabled"] and reranker["model"] == "i" and not kept.warnings
    said = load(tmp_path, '[models.reminder]\nenabled = true\nadapter = "k"\n\n'
                          '[models.decision]\nurl = "https://x.example"\n')
    assert [w.split(":")[0] for w in said.warnings] == ["models.reminder", "models.decision"]


def test_what_has_no_effect_is_said(tmp_path):
    config = load(tmp_path, '[recall]\nmin_trsut = 0.5\n\n[lifecyle]\nidle_seconds = 5\n\n'
                            '[models.reranker]\ncpu_strategy = "full"\n')
    assert config.values["models"]["reranker"]["cpu_strategy"] == "full" and config.values["lifecycle"]["idle_seconds"] == 60
    assert sorted(w.split(" ")[0] for w in config.warnings) == ["lifecyle", "models.reranker.cpu_strategy",
                                                                "recall.min_trsut"]


@pytest.mark.parametrize("text", [
    '[partitions]\nmode = "agent"\n',  # would silently share one store: not a setting, still refused
    '[partitions]\ndefault = "mine"\n',
    '[service]\nhost = "0.0.0.0"\n',  # loopback only
    '[service]\nport = 70000\n',
    '[recall]\nrepeat_turns = "6"\n',
    '[recall]\nenabled = 1\n',
    '[lifecycle]\nidle_seconds = -1\n',
    '[lifecycle]\nheartbeat_seconds = 30\nstale_after_seconds = 30\n',
    '[engine]\ndb_path = "elsewhere.db"\n',  # storage.database owns it
    '[recall]\nmax_facts = 3\n',  # the engine's count is not a setting: said, not ignored
    '[recall]\nsemantic_timeout_ms = 9000\n',  # longer than an agent waits for recall
    '[engine]\nsemantic_timeout_ms = 900\n',  # recall.semantic_timeout_ms owns it
    '[recall]\nexplicit_names = -1\n',
    '[recall]\nexplicit_names = true\n',  # a number of tokens, not a switch
    '[engine]\nexplicit_names = 100\n',
    '[models.embedding]\nurl = "https://example.invalid:8791"\n',  # the sidecar is local
    '[engine]\nlocal_embedding_sidecar = true\n',  # its requests do not go over the checked connection
    'version = 2\n',
    '[recall\nenabled = true\n',
])
def test_what_cannot_be_honoured_is_refused(tmp_path, text):
    with pytest.raises(settings.ConfigError):
        load(tmp_path, text)


def test_the_environment_overrides_the_file(tmp_path):
    config = load(tmp_path, "[lifecycle]\nidle_seconds = 90\n", {
        "AGENTS_MEMORY_LEDGER__LIFECYCLE__IDLE_SECONDS": "5", "AGENTS_MEMORY_LEDGER__MODELS__EMBEDDING__MODE": "local",
        "AGENTS_MEMORY_LEDGER__RECALL__ENABLED": "false", "UNRELATED": "1"})
    assert config.values["lifecycle"]["idle_seconds"] == 5 and config.values["recall"]["enabled"] is False
    assert config.values["models"]["embedding"]["mode"] == "local"
    with pytest.raises(settings.ConfigError):
        load(tmp_path, "", {"AGENTS_MEMORY_LEDGER__PARTITIONS__MODE": "agent"})


def test_models_and_engine_settings_reach_the_engine(tmp_path):
    config = load(tmp_path, '[storage]\ndatabase = "store/facts.db"\n\n[recall]\nmax_tokens = 800\nrepeat_turns = 3\n\n'
                            '[models.embedding]\nmode = "local"\nurl = "http://127.0.0.1:8791"\n\n'
                            '[models.reranker]\nenabled = true\nprofile = "instinct-2b-int8"\n'
                            'model = "models/judge"\nadapter = "models/judge.safetensors"\n\n'
                            '[engine]\ncatalog_enabled = true\nsemantic_tau = 0.6\n')
    assert settings.engine_settings(config) == {
        "catalog_enabled": True, "semantic_tau": 0.6, "db_path": str((tmp_path / "store" / "facts.db").resolve()),
        "min_trust_threshold": 0.3, "prefetch_repeat_turns": 3, "prefetch_max_tokens": 800,
        "semantic_timeout_ms": 400, "explicit_names": 3000, "semantic_enabled": True, "semantic_url": "http://127.0.0.1:8791", "semantic_judge": True,
        "semantic_judge_model": str((tmp_path / "models" / "judge").resolve())}


def test_one_setting_is_written_and_the_file_before_is_kept(tmp_path):
    load(tmp_path, "[lifecycle]\nidle_seconds = 90\n")
    assert settings.write(tmp_path, {"recall.semantic_timeout_ms": settings.parsed("3000"),
                                     "models.embedding.mode": settings.parsed("local")}) == [
        "models.embedding.mode", "recall.semantic_timeout_ms"]
    config = load(tmp_path)
    assert config.values["recall"]["semantic_timeout_ms"] == 3000 and config.values["lifecycle"]["idle_seconds"] == 90
    assert settings.engine_settings(config)["semantic_timeout_ms"] == 3000
    assert "idle_seconds = 90" in (tmp_path / "memory.toml.bak").read_text(encoding="utf-8")
    with pytest.raises(settings.ConfigError):
        settings.write(tmp_path, {"recall.semantic_timeout_ms": 9000})
    assert load(tmp_path).values["recall"]["semantic_timeout_ms"] == 3000  # nothing was written


def test_wide_recall_reaches_the_engine_only_when_asked_for(tmp_path):
    assert "semantic_wide" not in settings.engine_settings(load(tmp_path))
    assert settings.engine_settings(load(tmp_path, "[recall]\nexplicit_wide = true\n"))["semantic_wide"] is True
    with pytest.raises(settings.ConfigError):  # the named section owns it
        load(tmp_path, "[engine]\nsemantic_wide = true\n")


def test_the_names_behind_a_search_can_be_turned_off(tmp_path):
    assert settings.engine_settings(load(tmp_path, "[recall]\nexplicit_names = 0\n"))["explicit_names"] == 0


def test_localhost_is_the_address_the_sidecar_listens_on(tmp_path):
    config = load(tmp_path, '[models.embedding]\nmode = "local"\nurl = "http://localhost:8793"\n')
    assert config.values["models"]["embedding"]["url"] == "http://127.0.0.1:8793"
    assert settings.engine_settings(config)["semantic_url"] == "http://127.0.0.1:8793"
