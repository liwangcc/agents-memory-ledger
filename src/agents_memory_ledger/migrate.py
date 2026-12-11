"""Bringing an existing Holographic store into a data directory. The source is only read: a restorable copy of
it is made first, the copy becomes the new store, the engine opens it once, and the rows are counted on both
sides. From a Hermes profile, the plugin's settings come along into memory.toml."""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import __version__, backup, lifecycle
from . import config as settings
from .host import is_truthy_value

REPORT = "migration-report.json"
_MUST_MATCH = ("facts", "entities", "entity_aliases", "fact_entities")
# Hermes' names for what memory.toml has a named setting for, and the type that setting takes.
_NAMED = {"min_trust_threshold": ("recall.min_trust", float), "prefetch_repeat_turns": ("recall.repeat_turns", int),
          "prefetch_max_tokens": ("recall.max_tokens", int), "semantic_url": ("models.embedding.url", str),
          "semantic_judge_model": ("models.reranker.model", str),
          "semantic_timeout_ms": ("recall.semantic_timeout_ms", int)}
_SWITCHES = {"semantic_enabled": ("models.embedding.mode", "local", "off"),
             "semantic_judge": ("models.reranker.enabled", True, False)}


def _value(raw: str):
    raw = raw.strip()
    if raw and raw[0] in "\"'":
        end = raw.find(raw[0], 1)
        return raw[1:end] if end > 0 else raw[1:]
    raw = raw.split(" #", 1)[0].strip()
    if raw.lower() in ("true", "false"):
        return raw.lower() == "true"
    for number in (int, float):
        try:
            return number(raw)
        except ValueError:
            pass
    return None if raw in ("", "null", "~") else raw


def hermes_section(text: str) -> tuple[dict, list[str]]:
    """plugins.hermes-memory-store of a Hermes config.yaml as (settings, names not read), when it is the flat
    list of settings Hermes writes. Not a YAML parser: a setting holding a list or a mapping is not read."""
    found, unread, place, outer, inner, last = {}, [], "", 0, None, None
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent, body = len(line) - len(line.lstrip()), line.strip()
        head = body.split(" #")[0].rstrip()
        if indent == 0:
            place = "plugins" if head == "plugins:" else ""
        elif place == "plugins" and head.endswith(":") and head[:-1].strip("\"'") == "hermes-memory-store":
            place, outer, inner, last = "section", indent, None, None
        elif place == "section":
            if indent <= outer:
                place = "plugins"
                continue
            inner = indent if inner is None else inner
            key, colon, raw = body.partition(":")
            if indent > inner or not colon:  # the lines of a nested value
                if last is not None and last not in unread:
                    found.pop(last, None)
                    unread.append(last)
                continue
            last = key.strip().strip("\"'")
            value = _value(raw)
            if value is not None:
                found[last] = value
    return found, unread


def from_hermes(home: Path) -> dict:
    """Where a Hermes profile keeps its store and which of its settings memory.toml takes."""
    home = Path(home).expanduser().resolve()
    config = home / "config.yaml"
    section, unread = hermes_section(config.read_text(encoding="utf-8")) if config.is_file() else ({}, [])
    if str(section.get("scope", "profile")) != "profile":
        raise RuntimeError(f"This profile keeps one store per {section['scope']}: migrating those is not supported")
    database = str(section.pop("db_path", "$HERMES_HOME/memory_store.db"))
    for placeholder in ("${HERMES_HOME}", "$HERMES_HOME"):
        database = database.replace(placeholder, str(home))
    updates, skipped = {}, [f"{name} (a list or mapping)" for name in unread]
    section.pop("scope", None)
    defaults = settings.Config(home, settings.DEFAULTS)
    for name, value in section.items():
        if name.startswith("catalog_"):  # the fact catalog starts off here, whatever the profile had
            skipped.append(f"{name} (the fact catalog is off by default: [engine] catalog_enabled turns it on)")
            continue
        try:
            target = f"engine.{name}"
            if name in _SWITCHES:
                target, on, off = _SWITCHES[name]
                value = on if is_truthy_value(value) else off
            elif name in _NAMED:
                target, kind = _NAMED[name]
                value = kind(value)
            settings.changed(defaults, {target: value})  # what memory.toml refuses is left out and said
            updates[target] = value
        except (TypeError, ValueError) as exc:
            skipped.append(f"{name} = {value!r}" + (f" ({exc})" if isinstance(exc, settings.ConfigError) else ""))
    return {"database": Path(database).expanduser(), "updates": updates, "skipped": skipped}


def migrate(source: Path, data_dir: Path, *, updates: dict | None = None, skipped: list | None = None,
            export_json: bool = False) -> dict:
    """Copy the store *source* into *data_dir* and check the copy. Nothing is left in the data directory but the
    backup of the source when the check fails. *skipped* (settings from_hermes could not carry over) goes into
    the report, so that the record on disk says what is left to set by hand."""
    source, data_dir = Path(source).expanduser().resolve(strict=True), Path(data_dir).expanduser().resolve()
    config = settings.load(data_dir)
    target = config.file(config.values["storage"]["database"])
    if target.exists():
        raise RuntimeError(f"{target} already exists: this data directory has a store. Use another directory, "
                           "or `agents-memory-ledger restore` to replace the store on purpose.")
    if lifecycle.running(data_dir):
        raise RuntimeError("A memory service is running for this data directory: `agents-memory-ledger service stop` first.")
    text = settings.changed(config, updates) if updates and not config.path.exists() else None  # checked before any copy
    copied = backup.backup(source, data_dir / "backups", export_json=export_json)
    before = copied["stats"]["tables"]
    try:
        backup.restore(Path(copied["backup"]), target)
        if text is not None:
            config.path.write_text(text, encoding="utf-8")
            config = settings.load(data_dir)
        from .core import Memory

        Memory(data_dir, settings.engine_settings(config), mapped_facts=config.values["storage"]["mapped_facts"]).close()  # the engine brings the layout up to its version
        after = backup.stats(target)
        lost = {name: [before.get(name), after["tables"].get(name)] for name in _MUST_MATCH
                if before.get(name) != after["tables"].get(name)}
        if lost or after["tables"].get("fact_versions", 0) < before.get("fact_versions", 0):
            raise RuntimeError(f"The migrated store does not hold the same rows as the source: {lost or 'fact_versions'}")
    except BaseException:
        for leftover in (target, target.with_name(target.name + "-wal"), target.with_name(target.name + "-shm"),
                         *([config.path] if text is not None else [])):
            leftover.unlink(missing_ok=True)
        raise
    report = {
        "migrated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "version": __version__, "source": str(source),
        "backup": copied["backup"], "store": str(target), "tables_before": before, "tables_after": after["tables"],
        "changed_by_the_engine": {name: [before.get(name), count] for name, count in after["tables"].items()
                                  if "_fts" not in name and before.get(name) != count},
        "settings_written": sorted(updates) if text is not None else [],
        "settings_not_written": sorted(updates) if updates and text is None else [],
        "settings_skipped": list(skipped or []),
        "rollback": ["The source store was only read: to go back, point the agents at it again "
                     "(agents-memory-ledger agents remove codex / hermes, then the provider used before).",
                     f"To carry facts added after the migration back: agents-memory-ledger service stop; "
                     f"agents-memory-ledger backup \"{target}\" --out <dir>; agents-memory-ledger restore <that backup> \"{source}\""]}
    (data_dir / REPORT).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
