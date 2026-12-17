"""`agents-memory-ledger setup`: from an installed program to agents that recall. It makes the data directory and its
settings, creates or migrates the store, registers the adapters of the agents it finds, starts the service and
proves a write and a recall. Given a Python that can run the sidecar, it turns semantic recall on, times a
lookup on this machine and sets how long recall waits for one. It downloads no model and does not switch Hermes'
provider: it says how."""
from __future__ import annotations

import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

from . import backup, client, sidecar
from . import config as settings
from .adapters import install


def _gpu() -> dict:
    tool = shutil.which("nvidia-smi")
    if tool:
        try:
            listed = subprocess.run([tool, "--query-gpu=name,memory.total", "--format=csv,noheader"], timeout=15,
                                    capture_output=True, text=True, errors="replace",
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
            names = [line.strip() for line in listed.splitlines() if line.strip()]
            if names:
                return {"device": "cuda", "gpus": names}
        except (OSError, subprocess.SubprocessError):
            pass
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return {"device": "mps"}
    return {"device": "cpu"}


def _round_trip(data_dir: Path, write: bool, hold=None) -> dict:
    """The service answers; with *write*, a probe fact is stored, recalled before a turn, and erased again
    (through the approval the service asks for). The erased probe leaves one tombstone row in the store.
    *hold(session)* runs while the probe is in the store: the reranker is timed on a store that holds a fact."""
    session = client.Session(data_dir, "setup")
    hold = hold or (lambda _session: None)
    try:
        _, health = session.request("GET", "/v1/health")
        result = {"running": True, "facts": health["database"]["facts"]}
        if not write:
            hold(session)
            return result
        marker = uuid4().hex[:12]
        tool = {"tool": "fact_store", "session_id": f"setup-{marker}"}
        _, added = session.request("POST", "/v1/tools/call", {**tool, "args": {
            "action": "add", "title": "Setup probe", "origin": "said",
            "content": f"Agents' Memory Ledger setup probe {marker}: the lighthouse keeper files the tide report on Tuesdays."}})
        fact = added.get("result", {}).get("fact_id")
        if fact is None:
            hold(session)
            return {**result, "write_test": f"the probe was not stored: {added.get('result', added)}"}
        _, found = session.request("POST", "/v1/recall", {
            "prompt": f"When does the lighthouse keeper of setup probe {marker} file the tide report?",
            "session_id": tool["session_id"], "source": "explicit"})
        try:
            hold(session)
        finally:
            # at the revision it was stored with, as every write to an existing fact gives it
            forget = {**tool, "args": {"action": "forget", "fact_id": fact,
                                       "expect": added.get("result", {}).get("revs", {})}}
            _, preview = session.request("POST", "/v1/approvals/preview", forget)
            _, erased = session.request("POST", "/v1/approvals/execute",
                                        {"approval_token": preview.get("approval_token", "")})
        return {**result, "write_test": "stored, recalled and erased" if fact in found.get("fact_ids", [])
                and erased.get("result", {}).get("forgotten") else "failed",
                "recalled": fact in found.get("fact_ids", []), "erased": bool(erased.get("result", {}).get("forgotten"))}
    finally:
        session.close()


def _semantic_on(data_dir: Path, command: list, embedding_model, reranker_model,
                 reranker_adapter=None, reminder_adapter=None, reranker_profile="standard", reminder_model=None) -> None:
    """Write the settings that make the service run a sidecar. Nothing is written when a model or adapter is not there."""
    updates = {"models.embedding.mode": "local", "models.embedding.command": command}
    if embedding_model:
        updates["models.embedding.model"] = str(Path(embedding_model).expanduser().resolve())
    if reranker_model:
        updates.update({"models.reranker.enabled": True, "models.reranker.profile": reranker_profile,
                        "models.reranker.model": str(Path(reranker_model).expanduser().resolve())})
    if reranker_profile != "standard":
        if not (reranker_model and reranker_adapter):
            raise ValueError(f"--reranker-profile {reranker_profile} needs --reranker-model (the Instinct 2B base) "
                             "and --reranker-adapter (models/instinct-2b/adapter-24l-e2.safetensors)")
        if reminder_adapter and not reminder_model:
            raise ValueError("With Instinct 2B, --reminder-adapter needs --reminder-model (the Qwen3-Reranker-0.6B base)")
        # the wait models/instinct-2b/README.md sets: a long query and twelve long facts took 2.55 s on a 4060 Laptop
        updates["recall.semantic_timeout_ms"] = max(3000, settings.load(data_dir).values["recall"]["semantic_timeout_ms"])
    if reminder_model:
        updates["models.reminder.model"] = str(Path(reminder_model).expanduser().resolve())
    if reranker_adapter:
        if not reranker_model:
            raise ValueError("--reranker-adapter goes with --reranker-model (the official Qwen3-Reranker-0.6B base)")
        adapter_path = Path(reranker_adapter).expanduser().resolve()
        if not adapter_path.is_file():
            raise ValueError(f"{adapter_path} is not a reranker adapter file (expected e.g. models/recall-lora/adapter.safetensors)")
        updates["models.reranker.adapter"] = str(adapter_path)
    if reminder_adapter:
        if not (reranker_model and reranker_adapter):
            raise ValueError("--reminder-adapter shares the reranker base, so pass --reranker-model and --reranker-adapter too")
        reminder_path = Path(reminder_adapter).expanduser().resolve()
        if not (reminder_path / "adapter_model.safetensors").is_file():
            raise ValueError(f"{reminder_path} is not a reminder adapter directory (it has no adapter_model.safetensors)")
        updates["models.reminder.adapter"] = str(reminder_path)
    config = settings.load(data_dir)
    models = [updates.get("models.embedding.model") or config.file(config.values["models"]["embedding"]["model"]),
              *([updates["models.reranker.model"]] if reranker_model else []),
              *([updates["models.reminder.model"]] if reminder_model else [])]
    for model in models:
        if not (Path(model) / "config.json").is_file():
            raise ValueError(f"{model} is not a downloaded model directory (it has no config.json): name it with "
                             "--embedding-model / --reranker-model")
    client.stop(data_dir)  # a running service would go on without the sidecar
    settings.write(data_dir, updates)


def _fit(session, data_dir: Path, codex_home: Path, hermes_home: Path, wait: float) -> dict:
    """Semantic recall was just turned on: wait for the sidecar to load, and let the doctor time a lookup and the
    reranker. What it measured, what it said, and the settings that have to change ("changes": written by run())."""
    from . import doctor

    deadline = time.monotonic() + wait
    while True:
        seen = session.request("GET", "/v1/health")[1]["semantic"]
        if seen["state"] != "starting" or time.monotonic() > deadline:
            break
        time.sleep(1.0)
    report = {key: seen[key] for key in ("state", "detail", "device", "judge_loaded", "reminder_loaded")
              if seen.get(key) is not None}
    report["loaded"] = seen["state"] in ("ready", "indexing")
    if not report["loaded"]:
        why = {"starting": f"is still loading its models after {wait:.0f} seconds",
               "incompatible": f"cannot be used ({sidecar.INCOMPATIBLE})"}.get(seen["state"], "is not serving")
        return {**report, "calibrated": False, "changes": {},
                "problem": f"The sidecar {why}, so nothing was timed and recall is lexical for now. What it printed "
                           f"is in {data_dir / sidecar.OUTPUT}; agents-memory-ledger doctor says what to do."}
    config = settings.load(data_dir)
    url, store = sidecar.address(config), sidecar.store_id(config.file(config.values["storage"]["database"]))
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:  # a migrated store is indexed first: only then is a lookup's time a lookup's
        if sidecar.lacking(url, store, index=True, timeout=min(60.0, max(1.0, deadline - time.monotonic()))) == 0:
            break
        time.sleep(0.5)
    report.update(measured={}, said=[], changes={})
    for finding in doctor.examine(data_dir, codex_home, hermes_home)["findings"]:
        if finding["check"] in ("models.speed", "models.index", "models.embedding", "models.reranker"):
            report["measured"].update(finding.get("measured", {}))
            report["said"].append(finding["message"])
            report["changes"].update(finding.get("set", {}))
    # calibrated: a lookup was timed (a number, not the lack of an answer). Without it nothing is changed.
    report["calibrated"] = isinstance(report["measured"].get("lookup_ms"), int)
    if not report["calibrated"]:
        report["changes"] = {}
        report["problem"] = ("The sidecar serves, but a lookup could not be timed yet (models.sidecar.said has why): "
                             "the settings are as they were. Run agents-memory-ledger doctor in a while; it names what to set.")
    return report


def run(data_dir: Path, *, source: Path | None = None, from_hermes: Path | None = None, codex_home: Path,
        hermes_home: Path, agents: bool = True, write_test: bool = True, sidecar_command: list | None = None,
        embedding_model: Path | None = None, reranker_model: Path | None = None,
        reranker_adapter: Path | None = None, reminder_adapter: Path | None = None, sidecar_wait: float = 180.0,
        reranker_profile: str = "standard", reminder_model: Path | None = None,
        opencode_home: Path | None = None, dsh_home: Path | None = None, zcode_config: Path | None = None,
        claude_home: Path | None = None) -> dict:
    """*opencode_home*, *dsh_home*, *zcode_config*: where to look for OpenCode, DeepSeek Harness and ZCode; None looks
    for none of them."""
    data_dir = Path(data_dir).expanduser().resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"data_dir": str(data_dir)}
    config = settings.load(data_dir)
    database = config.file(config.values["storage"]["database"])
    if database.exists():
        report["store"] = {"kept": str(database), "facts": backup.stats(database)["tables"].get("facts")}
    elif source or from_hermes:
        from . import migrate

        found = migrate.from_hermes(from_hermes) if from_hermes else {"database": source, "updates": None, "skipped": []}
        moved = migrate.migrate(source or found["database"], data_dir, updates=found["updates"],
                                skipped=found["skipped"])
        report["store"] = {"migrated_from": moved["source"], "backup": moved["backup"],
                           "facts": moved["tables_after"].get("facts"), "settings_written": moved["settings_written"],
                           "settings_skipped": found["skipped"]}
    else:
        report["store"] = {"new": str(database)}
    if not config.path.exists():
        config.path.write_text(settings.default_text(), encoding="utf-8")
    if sidecar_command:
        _semantic_on(data_dir, sidecar_command, embedding_model, reranker_model,
                     reranker_adapter=reranker_adapter, reminder_adapter=reminder_adapter,
                     reranker_profile=reranker_profile, reminder_model=reminder_model)
    config = settings.load(data_dir)
    report["settings"] = {"file": str(config.path), "warnings": config.warnings}
    report["gpu"] = _gpu()
    embedding = config.values["models"]["embedding"]
    report["models"] = {"semantic_recall": embedding["mode"], "reranker": config.values["models"]["reranker"]["enabled"]}
    next_steps = []
    if embedding["mode"] == "local" and not embedding["command"]:
        next_steps.append("Semantic recall is on but nothing starts its sidecar: set [models.embedding] command (and "
                          f'model) in memory.toml, or run a sidecar for this store yourself (SEMANTIC_DB="{database}"). '
                          "Until one answers, recall is lexical.")
    elif embedding["mode"] != "local":
        next_steps.append("Recall is currently lexical-only (misses paraphrases and cross-lingual queries). For the full "
                          "semantic stack (Instinct 2B INT8 on a BF16 CUDA GPU, ~3.1 GiB VRAM; or BGE-M3 only on CPU): "
                          "agents-memory-ledger setup --semantic-python <Python with torch, transformers, safetensors, "
                          "sentence-transformers> --embedding-model <bge-m3 dir> [--reranker-profile instinct-2b-int8 "
                          "--reranker-model <instinct-base dir> --reranker-adapter "
                          "<models/instinct-2b/adapter-24l-e2.safetensors> --reminder-model <qwen3-base dir> "
                          "--reminder-adapter <models/keep-lora>] (see README.md).")
    report["agents"] = {}
    homes = {"codex": codex_home, "hermes": hermes_home, "opencode": opencode_home, "dsh": dsh_home,
             "zcode": zcode_config, "claude-code": claude_home}
    for agent, home in ((agent, homes[agent]) for agent in install.FOUND if homes[agent] is not None):
        name = agent.replace("-", "_")
        if not install.found(agent, home):
            report["agents"][agent] = "not found"
        elif not agents:
            report["agents"][agent] = install.guarded(getattr(install, f"{name}_status"), data_dir, home)
        else:
            status = install.guarded(getattr(install, f"install_{name}"), data_dir, home)
            report["agents"][agent] = {k: v for k, v in status.items() if k not in ("next", "rollback", "approvals")}
            next_steps.append(status["next"] if "next" in status else f"{agent} was not set up: {status['error']}")
            if status.get("older_bridge_registered"):
                next_steps.append("The older hermes_shared_memory bridge is still registered in Codex and would recall "
                                  "a second time: agents-memory-ledger agents remove bridge")
    fitted: dict = {}
    report["service"] = _round_trip(
        data_dir, write_test,
        (lambda session: fitted.update(_fit(session, data_dir, codex_home, hermes_home, sidecar_wait)))
        if sidecar_command else None)
    if sidecar_command:
        changes = fitted.pop("changes", {})
        if changes:
            settings.write(data_dir, changes)
            client.stop(data_dir)  # the next client starts the service with them
        values = settings.load(data_dir).values
        # what the request came to: as memory.toml now has it
        report["models"].update(semantic_recall=values["models"]["embedding"]["mode"],
                                reranker=values["models"]["reranker"]["enabled"])
        report["models"]["sidecar"] = {**fitted, "written": changes,
                                       "wait_ms": values["recall"]["semantic_timeout_ms"]}
        if reranker_model and not values["models"]["reranker"]["enabled"] and "problem" not in fitted:
            next_steps.append("The reranker was turned off (models.sidecar.said has why). To try again, run this "
                              "setup command again when the store holds facts, or agents-memory-ledger config --set "
                              "models.reranker.enabled true, agents-memory-ledger service stop, and then agents-memory-ledger doctor.")
    from . import doctor

    checked = doctor.examine(data_dir, codex_home, hermes_home)
    report["doctor"] = {"ok": checked["ok"], "errors": checked["errors"], "warnings": checked["warnings"]}
    report["next"] = [*next_steps, "agents-memory-ledger doctor shows what is left; agents-memory-ledger ui opens the settings page."]
    report["rollback"] = ("agents-memory-ledger agents remove codex (likewise hermes, opencode, dsh, zcode, claude-code: each one "
                          "set up above); set Hermes' memory.provider back and take the agents_memory_ledger entry "
                          "out of mcp_servers in its config.yaml, and dsh's lines out of its cordis.patch.yml. A "
                          "migrated source store was only read and is unchanged.")
    return report
