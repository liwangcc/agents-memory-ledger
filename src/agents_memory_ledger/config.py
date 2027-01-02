"""memory.toml: the one place the service, storage, recall, models and lifecycle are configured. A missing key
takes the daily Hermes setup's behaviour, a key this version does not know is reported, and a value it cannot
honour is an error instead of a silent fallback."""
from __future__ import annotations

import copy
import json
import os
import re
import shutil
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

FILE = "memory.toml"
ENV_DIR = "AGENTS_MEMORY_LEDGER_DIR"
ENV_PREFIX = "AGENTS_MEMORY_LEDGER__"  # AGENTS_MEMORY_LEDGER__LIFECYCLE__IDLE_SECONDS=5 overrides lifecycle.idle_seconds
LOOPBACK = {"127.0.0.1", "::1", "localhost"}
# The longest recall may wait for the semantic sidecar: Codex's hook and the Hermes provider give recall 8 seconds.
DEFAULT_SIDECAR_URL = "http://127.0.0.1:8791"
RECALL_LIMIT_MS = 7000
_SIDECAR_URL = re.compile(r"http://(127\.0\.0\.1|localhost):\d{1,5}/?")
_AGENT = re.compile(r"[A-Za-z0-9_.:-]{1,64}")
_DECISION_URL = re.compile(r"https://[^\s/@]+(/\S*)?|http://(127\.0\.0\.1|localhost|\[::1\])(:\d{1,5})?(/\S*)?")

DEFAULTS: dict = {
    "version": 1,
    "service": {"host": "127.0.0.1", "port": "auto", "token_file": "service.token"},
    "storage": {"database": "memory_store.db", "mapped_facts": True, "journal_mode": "wal", "backup_before_migration": True},
    # semantic_timeout_ms: how long recall waits for the sidecar before it goes on with the lexical facts alone.
    # unverified_turns: a new turn whose host does not say a person opened it (Codex, Hermes without
    # patches/hermes-turn-origin.patch): "recall" it as a person's, or "refuse" it (only a vouched person's turn recalls)
    "recall": {"enabled": True, "max_facts": 5, "max_tokens": 0, "min_trust": 0.3, "repeat_turns": 6,
               "trivial_prompts": "skip", "semantic_timeout_ms": 400, "unverified_turns": "recall",
               # explicit_wide: a recall the model asks for itself reads a deeper pool and shows the facts close to
               # the judge's best (engine/semantic/wide_recall.py). The optional hs judge also works on CPU.
               # explicit_expand: in a store of 300 facts or more it then searches again, with words of its own
               # (engine/semantic/widen.py). Nothing happens without explicit_wide.
               "explicit_wide": False, "explicit_expand": True,
               # explicit_names: tokens for the names of the store's other facts behind such a recall's facts in full
               # (engine/semantic/name_list.py), the closest first; about 17 a name. 0: none, two pointers instead.
               "explicit_names": 3000,
               # antigravity_reply: Antigravity's hooks are not given what the agent said last. True: theirs reads it at the end
               # of the conversation's own record, which the event names (adapters/antigravity.py). Else no record is opened.
               "antigravity_reply": False},
    # command: the program that serves the semantic sidecar for this store, run and stopped by the service;
    # "{server}" in it is the sidecar script this package ships. Empty: the service starts none.
    # reranker.adapter: the 24-layer Instinct 2B recall adapter file (models/instinct-2b/adapter-24l-mlp-e2.safetensors).
    # reranker.model is the pinned srpone/zoowork-instinct-reranker-2b base it was trained on. Profile instinct-4b-int4 takes
    # the packed 4B instead, which needs no adapter, and hs-rerank-1 in wide_hs to pick what it reads (engine/semantic/chosen.py).
    "models": {"embedding": {"mode": "off", "model": "models/bge-m3", "url": "auto", "command": [],
                             "idle_unload_seconds": 60},
               "reranker": {"enabled": False, "model": "", "adapter": "", "cpu_strategy": "reduced",
                            "profile": "instinct-2b-int8", "wide_hs": ""}},
    "lifecycle": {"start_on_client_connect": True, "idle_seconds": 60, "heartbeat_seconds": 10,
                  "stale_after_seconds": 30},
    # token_seconds: how long a person has to answer a preview (Hermes waits 300 seconds for an approval by default)
    # language: the words of an approval, "en" or "zh"
    # unasked_agents: the agents (their --agent name) whose writes are put to no one, deletions included: for a host
    # that cannot say it asks no one (Antigravity's hooks do not say its permission mode), on the person's word
    "approvals": {"mode": "inherit-host", "batch_delete": "one-confirmation", "token_seconds": 600, "language": "en",
                  "unasked_agents": []},
    "adapters": {"codex": {"enabled": True, "automatic_recall": True},
                 "hermes": {"enabled": True, "automatic_recall": True}},
    # main: the one agent that may leave work for the others in the handoff box (handoff.py), by its --agent name.
    # Empty or "off": the box is off, and no agent is shown its tool. folder: where it lies; never the data directory itself.
    "handoff": {"main": "", "folder": "handoff"},
    "engine": {},  # any other setting of the Holographic engine, passed through as written
}
# Values this version can honour. The rest of what the specification names is refused, not ignored: a partition
# mode that silently shared one store would put every agent's facts where the user asked for them apart.
CHOICES = {
    "storage.journal_mode": {"wal", "delete"}, "recall.trivial_prompts": {"skip", "recall"},
    "recall.unverified_turns": {"recall", "refuse"},
    "recall.max_facts": {5},  # the engine's own count: 5 facts by words, 7 with the semantic ones
    "models.embedding.mode": {"off", "local"}, "approvals.mode": {"inherit-host"},
    "models.reranker.profile": {"instinct-2b-bf16", "instinct-2b-int8", "instinct-4b-int4"},
    "approvals.batch_delete": {"one-confirmation"}, "approvals.language": {"en", "zh"},
}
# Read and checked, without effect until the stage that uses them: named in a warning when the file sets them.
NOT_APPLIED = {
    "models.embedding.idle_unload_seconds", "models.reranker.cpu_strategy", "adapters.codex.enabled",
    "adapters.codex.automatic_recall", "adapters.hermes.enabled", "adapters.hermes.automatic_recall",
}
# Engine settings the named sections own: [engine] may not set them a second way.
OWNED = {"db_path": "storage.database", "min_trust_threshold": "recall.min_trust",
         "prefetch_repeat_turns": "recall.repeat_turns", "prefetch_max_tokens": "recall.max_tokens",
         "semantic_timeout_ms": "recall.semantic_timeout_ms", "semantic_wide": "recall.explicit_wide",
         "semantic_expand": "recall.explicit_expand", "explicit_names": "recall.explicit_names",
         "semantic_wide_hs": "models.reranker.wide_hs",
         "semantic_enabled": "models.embedding.mode", "semantic_url": "models.embedding.url",
         "semantic_judge": "models.reranker.enabled", "semantic_judge_model": "models.reranker.model"}


# Engine settings this version refuses, and why.
NOT_SUPPORTED = {"local_embedding_sidecar": "its requests carry fact text to the sidecar without asking it, on the "
                                            "same connection, which store it indexes"}


class ConfigError(ValueError):
    """memory.toml (or an override) says something this version cannot do."""


@dataclass
class Config:
    data_dir: Path
    values: dict
    warnings: list[str] = field(default_factory=list)

    @property
    def path(self) -> Path:
        return self.data_dir / FILE

    def file(self, name: str) -> Path:
        """A configured path: absolute, or relative to the data directory."""
        return (self.data_dir / Path(name).expanduser()).resolve()


def default_data_dir() -> Path:
    if os.environ.get(ENV_DIR):
        return Path(os.environ[ENV_DIR]).expanduser()
    if os.name == "nt":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "AgentsMemoryLedger"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "AgentsMemoryLedger"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "agents-memory-ledger"


def _overrides(given: dict, environ) -> None:
    for name, raw in environ.items():
        if not name.startswith(ENV_PREFIX):
            continue
        *sections, key = name[len(ENV_PREFIX):].lower().split("__")
        value, node = parsed(raw), given
        for section in sections:
            node = node.setdefault(section, {})
            if not isinstance(node, dict):
                raise ConfigError(f"{name} names a setting inside {section}, which is not a section")
        node[key] = value


def parsed(raw: str):
    """A value given as text (an environment override, `config --set`): a TOML value, else the bare word."""
    try:
        return tomllib.loads(f"v = {raw}")["v"]
    except tomllib.TOMLDecodeError:
        return raw


def _merge(known: dict, given: dict, where: str, config: Config) -> dict:
    out = copy.deepcopy(known)
    for key, value in given.items():
        name = f"{where}{key}"
        if name == "engine":
            if not isinstance(value, dict):
                raise ConfigError("engine must be a table of engine settings")
            for owned in value.keys() & OWNED.keys():
                raise ConfigError(f"engine.{owned} is set by {OWNED[owned]}: set it there")
            for refused in value.keys() & NOT_SUPPORTED.keys():
                raise ConfigError(f"engine.{refused} is not supported in this version: {NOT_SUPPORTED[refused]}")
            out[key] = dict(value)
        elif key not in known:
            config.warnings.append(f"{name} is not a setting of this version and was ignored")
        elif isinstance(known[key], dict):
            if not isinstance(value, dict):
                raise ConfigError(f"{name} must be a section")
            out[key] = _merge(known[key], value, f"{name}.", config)
        else:
            out[key] = _checked(name, value, known[key])
            if name in NOT_APPLIED and out[key] != known[key]:
                config.warnings.append(f"{name} is read but has no effect in this version yet")
    return out


def _checked(name: str, value, default):
    if name == "service.port":
        if value == "auto" or (type(value) is int and 0 < value < 65536):
            return value
        raise ConfigError('service.port must be "auto" or a port number')
    kind = type(default)
    if kind is float and type(value) is int:
        value = float(value)
    if type(value) is not kind:  # bool is not an int here
        raise ConfigError(f"{name} must be {kind.__name__}, not {type(value).__name__}")
    if name in CHOICES and value not in CHOICES[name]:
        raise ConfigError(f"{name} = {value!r} is not supported in this version: use one of "
                          f"{', '.join(sorted(map(str, CHOICES[name])))}")
    if kind is list and not all(isinstance(item, str) for item in value):
        raise ConfigError(f"{name} must be a list of strings")
    if kind in (int, float) and value < 0:
        raise ConfigError(f"{name} must not be negative")
    return value


RERANKER_RETIRED = (
    'models.reranker: the Qwen3-Reranker-0.6B reranker (profile "standard") was retired on 2026-12-22, so recall runs '
    "without a reranker and brings more facts that do not belong. With an NVIDIA RTX 30 series or newer GPU and 4 GB "
    "of its memory, run installers\\windows\\install.ps1 -Full to get Instinct 2B. If the model named there is "
    'Instinct 2B already, set profile = "instinct-2b-int8" beside it')


def _retired(given: dict, config: Config) -> None:
    """Take out of a memory.toml what versions before 2026-12-22 wrote and this one no longer has. They wrote profile =
    "standard" into every file, with a reranker or without; a file with none is older than the profiles and means it."""
    models = given.get("models")
    if not isinstance(models, dict):
        return
    for name, used in (("reminder", "enabled"), ("decision", "url")):
        table = models.pop(name, None)
        if isinstance(table, dict) and table.get(used):
            config.warnings.append(f"models.{name}: saving reminders were retired on 2026-12-22, so this was ignored")
    reranker = models.get("reranker")
    if not isinstance(reranker, dict):
        return
    on = reranker.get("enabled")
    if reranker.get("profile", "standard" if on else "") == "standard":
        if on:
            config.warnings.append(RERANKER_RETIRED)
        for name in ("profile", "enabled", "model", "adapter"):
            reranker.pop(name, None)


def _checked_whole(given: dict, config: Config) -> dict:
    """*given* over the defaults, with the rules that span more than one setting."""
    # one shared store: a partition asked for must not be taken and shared silently (docs/SPEC.md 9.3); the
    # all-shared section older versions wrote into every memory.toml is taken without a word
    asked = given.pop("partitions", None)
    if asked is not None and (not isinstance(asked, dict) or any(value != "shared" for value in asked.values())):
        raise ConfigError("there is one shared store: [partitions] would separate nothing, so take it out")
    values = _merge(DEFAULTS, given, "", config)
    if values["version"] != 1:  # where a later layout's migration goes
        raise ConfigError(f"{FILE} is version {values['version']}; this program reads version 1")
    if values["service"]["host"] not in LOOPBACK:
        raise ConfigError("service.host must be a loopback address (127.0.0.1, ::1 or localhost)")
    if values["lifecycle"]["stale_after_seconds"] <= values["lifecycle"]["heartbeat_seconds"]:
        raise ConfigError("lifecycle.stale_after_seconds must be longer than lifecycle.heartbeat_seconds")
    if values["handoff"]["main"] == "off":  # an empty value is hard to type in some shells
        values["handoff"]["main"] = ""
    if values["handoff"]["main"] and not _AGENT.fullmatch(values["handoff"]["main"]):
        raise ConfigError("handoff.main is the name of one agent, such as codex or claude-code")
    if config.file(values["handoff"]["folder"]) in (config.data_dir, *config.data_dir.parents):
        raise ConfigError("handoff.folder must be a folder of its own: what is in it gets deleted")
    if not 0 < values["recall"]["semantic_timeout_ms"] <= RECALL_LIMIT_MS:
        raise ConfigError(f"recall.semantic_timeout_ms must be between 1 and {RECALL_LIMIT_MS}: the agents wait 8 "
                          "seconds for recall before a turn")
    url = values["models"]["embedding"]["url"]
    if url != "auto" and not _SIDECAR_URL.fullmatch(url):
        raise ConfigError('models.embedding.url must be "auto" or a local address such as http://127.0.0.1:8791')
    # the sidecar listens on 127.0.0.1: "localhost" is tried as ::1 first, half a second lost on every request
    values["models"]["embedding"]["url"] = url.replace("//localhost:", "//127.0.0.1:")
    reranker = values["models"]["reranker"]
    if reranker["enabled"] and reranker["profile"] == "instinct-4b-int4":
        if not reranker["model"] or not reranker["wide_hs"]:
            raise ConfigError("Instinct 4B requires models.reranker.model and models.reranker.wide_hs")
    elif reranker["enabled"] and (not reranker["model"] or not reranker["adapter"]):
        raise ConfigError("Instinct 2B requires models.reranker.model and models.reranker.adapter")
    return values


def load(data_dir: Path | None = None, environ=os.environ) -> Config:
    """The settings of *data_dir*: memory.toml when it exists, then environment overrides, over the defaults."""
    config = Config(Path(data_dir or default_data_dir()).expanduser().resolve(), {})
    given: dict = {}
    if config.path.is_file():
        try:
            given = tomllib.loads(config.path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"{config.path} is not valid TOML: {exc}") from None
    _overrides(given, environ)
    _retired(given, config)
    config.values = _checked_whole(given, config)
    return config


def engine_settings(config: Config) -> dict:
    """What the Holographic engine is constructed with."""
    values = config.values
    recall, embedding, reranker = values["recall"], values["models"]["embedding"], values["models"]["reranker"]
    settings = {**values["engine"], "db_path": str(config.file(values["storage"]["database"])),
                "min_trust_threshold": recall["min_trust"], "prefetch_repeat_turns": recall["repeat_turns"],
                "prefetch_max_tokens": recall["max_tokens"], "semantic_timeout_ms": recall["semantic_timeout_ms"],
                "explicit_names": recall["explicit_names"]}
    if recall["explicit_wide"]:
        settings["semantic_wide"] = True
        if recall["explicit_expand"]:
            settings["semantic_expand"] = True
        if reranker["wide_hs"]:
            settings["semantic_wide_hs"] = True
    if embedding["mode"] == "local":
        settings["semantic_enabled"] = True
        settings["semantic_url"] = DEFAULT_SIDECAR_URL if embedding["url"] == "auto" else embedding["url"]
    if reranker["enabled"]:
        settings["semantic_judge"] = True
        if reranker["model"]:
            settings["semantic_judge_model"] = str(config.file(reranker["model"]))
    return settings


def _toml(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    # a JSON string or array of plain values is the same text in TOML (a Windows path keeps its backslashes)
    return json.dumps(value, ensure_ascii=False) if isinstance(value, (str, list)) else str(value)


def render(values: dict) -> str:
    """*values* (the shape of DEFAULTS) as the text of memory.toml."""
    lines = ["# Agents' Memory Ledger. Paths are absolute or relative to this directory. No tokens or keys belong here.",
             f"version = {values['version']}"]

    def section(name: str, table: dict) -> None:
        plain = {k: v for k, v in table.items() if not isinstance(v, dict)}
        if plain or not table:
            lines.extend(["", f"[{name}]", *(f"{k} = {_toml(v)}" for k, v in plain.items())])
        for key, value in table.items():
            if isinstance(value, dict):
                section(f"{name}.{key}", value)

    for name, table in values.items():
        if isinstance(table, dict):
            section(name, table)
    return "\n".join(lines) + "\n"


def default_text() -> str:
    """memory.toml with every default written out, for `agents-memory-ledger config --init`."""
    return render(DEFAULTS)


def changed(config: Config, updates: dict) -> str:
    """The text of memory.toml with *updates* applied ({"lifecycle.idle_seconds": 120, ...}), checked as a file
    is. Raises ConfigError when a name is unknown or a value cannot be honoured; nothing is written here."""
    values = copy.deepcopy(config.values)
    for name, value in updates.items():
        *sections, key = name.split(".")
        node = values
        for section in sections:
            node = node.get(section) if isinstance(node, dict) else None
        if not isinstance(node, dict) or (key not in node and sections != ["engine"]):
            raise ConfigError(f"{name} is not a setting of this version")
        node[key] = value
    text = render(values)
    _checked_whole(tomllib.loads(text), Config(config.data_dir, {}))  # the same checks a file gets
    return text


def write(data_dir: Path, updates: dict) -> list[str]:
    """Apply *updates* to memory.toml (the file alone: an environment override is not written into it), keeping
    the previous file as memory.toml.bak. Raises ConfigError and writes nothing when the result is not valid."""
    on_disk = load(data_dir, {})
    text = changed(on_disk, updates)
    if on_disk.path.is_file():
        shutil.copy2(on_disk.path, on_disk.path.with_name(on_disk.path.name + ".bak"))
    on_disk.path.parent.mkdir(parents=True, exist_ok=True)
    on_disk.path.write_text(text, encoding="utf-8")
    return sorted(updates)
