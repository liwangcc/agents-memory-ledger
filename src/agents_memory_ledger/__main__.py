"""agents-memory-ledger: first setup and migration, the service of a data directory (start, stop, status, config, logs,
ui), the adapters of Codex, Hermes, OpenCode, ZCode and DeepSeek Harness (agents), the doctor, a recall test, and the
stats, backup and restore of a fact store file; the daily review of what the user said to their agents (daily); and the
user's answer to a change an agent could not put to them (approve); and the box of work one agent leaves for another (handoff).

Every command prints JSON, but for `handoff guide` and `handoff next`: text for an agent to follow. Exit codes: 0 done, 1 failed ({"error": ...} on stderr), 2 wrong usage,
3 `service run` found another instance already serving the data directory, 4 `doctor` found errors, or `setup`
could not get the semantic sidecar it was asked for to serve."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import __version__, backup, client, handoff_face, lifecycle
from . import config as settings


PROBLEMS = 4  # exit code of `doctor` when it found errors, and of `setup` when the sidecar asked for does not serve


def _dir(options) -> Path:
    return Path(options.data_dir or settings.default_data_dir()).expanduser().resolve()


def _recall(options) -> dict:
    data_dir, started = _dir(options), time.perf_counter()
    if options.direct:  # open the store in this process: for a copy nobody serves, such as a migration drill
        from .core import Memory

        config = settings.load(data_dir)
        memory = Memory(data_dir, settings.engine_settings(config), mapped_facts=config.values["storage"]["mapped_facts"])
        try:
            found = memory.recall(options.prompt, agent="cli", session_id=options.session, source="explicit")
        finally:
            memory.close()
    else:
        status, found = client.call(client.ensure(data_dir), "POST", "/v1/recall",
                                    {"prompt": options.prompt, "session_id": options.session, "source": "explicit",
                                     "wait": 20})
        if status != 200:
            raise RuntimeError(f"{found.get('code')}: {found.get('message')}")
    return {**found, "seconds": round(time.perf_counter() - started, 3)}


def _restore(options) -> dict:
    if lifecycle.running(options.database.resolve().parent):
        raise RuntimeError("A memory service is using this store: run `agents-memory-ledger service stop` first.")
    return backup.restore(options.backup, options.database)


def _service(options):
    data_dir = _dir(options)
    if options.action == "run":
        from .service import serve

        code = serve(settings.load(data_dir))
        return {"already_running": code == lifecycle.ALREADY_RUNNING, "data_dir": str(data_dir)}, code
    if options.action == "stop":
        return {"stopped": True, "was_running": client.stop(data_dir)}
    service = client.ensure(data_dir)
    return {key: service[key] for key in ("url", "pid", "version", "started_at")}


def _status(options) -> dict:
    data_dir = _dir(options)
    service = client.find(data_dir)
    if service:
        _, report = client.call(service, "GET", "/v1/diagnostics")
        return {"data_dir": str(data_dir),
                "service": {"running": True, **{key: service[key] for key in ("url", "pid", "version", "started_at")}},
                **{key: report[key] for key in ("database", "semantic", "clients", "config_warnings")}}
    config = settings.load(data_dir)
    database = config.file(config.values["storage"]["database"])
    facts = backup.stats(database)["tables"].get("facts") if database.is_file() else None
    return {"data_dir": str(data_dir), "service": {"running": False},
            "database": {"file": str(database), "facts": facts}, "config_warnings": config.warnings}


def _config(options) -> dict:
    data_dir = _dir(options)
    path = data_dir / settings.FILE
    if options.init and not path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(settings.default_text(), encoding="utf-8")
    written = settings.write(data_dir, {name: settings.parsed(raw) for name, raw in options.set}) if options.set else []
    config = settings.load(data_dir)
    return {"data_dir": str(data_dir), "file": str(path), "file_exists": path.is_file(), "values": config.values,
            "warnings": config.warnings,
            **({"written": written, "restart_required": bool(lifecycle.running(data_dir))} if written else {})}


def _approve(options) -> dict:
    from . import approve

    return approve.ask(_dir(options))


def _logs(options) -> dict:
    path = _dir(options) / lifecycle.LOG
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()[-options.lines:] if path.is_file() else []
    return {"file": str(path), "lines": lines}


def _agents(options) -> dict:
    from .adapters import install

    data_dir = _dir(options)
    homes = {"codex": install.codex_home(options.codex_home), "hermes": install.hermes_home(options.hermes_home),
             "opencode": install.opencode_home(options.opencode_home),
             "claude-code": install.claude_home(data_dir, options.claude_home),
             "zcode": install.zcode_config(data_dir, options.zcode_config), "dsh": install.dsh_home(options.dsh_home),
             "antigravity": install.antigravity_home(options.antigravity_home)}
    if options.action == "list":
        service = client.find(data_dir)
        hermes = install.guarded(install.hermes_status, data_dir, homes["hermes"])
        if hermes.get("plugin") == "installed":
            steps = install.hermes_steps(data_dir, homes["hermes"], hermes)
            if steps:
                hermes["next"] = "; ".join([*steps, "restart Hermes"]) + "."
        return {"data_dir": str(data_dir),
                "codex": install.guarded(install.codex_status, data_dir, homes["codex"]), "hermes": hermes,
                "opencode": install.guarded(install.opencode_status, data_dir, homes["opencode"]),
                "zcode": install.guarded(install.zcode_status, data_dir, homes["zcode"]),
                "dsh": install.guarded(install.dsh_status, data_dir, homes["dsh"]),
                "claude-code": install.guarded(install.claude_code_status, data_dir, homes["claude-code"]),
                "antigravity": install.guarded(install.antigravity_status, data_dir, homes["antigravity"]),
                "connected": client.call(service, "GET", "/v1/diagnostics")[1]["clients"] if service else []}
    if options.agent == "bridge":
        if options.action != "remove":
            raise ValueError("the older bridge can only be removed")
        return install.remove_bridge(data_dir, homes["codex"])
    if options.tools and (options.action, options.agent) != ("install", "hermes"):
        raise ValueError("--tools goes with `agents install hermes`")
    if not options.agent:
        if options.action == "install":  # every agent whose settings directory is on this machine
            return _offered(data_dir, install.install_found(data_dir, homes))
        raise ValueError("name the agent to remove: " + ", ".join(install.FOUND))
    more = {"tools": options.tools} if options.tools else {}
    done = getattr(install, f"{options.action}_{options.agent.replace('-', '_')}")(data_dir, homes[options.agent], **more)
    # the agent's own memory beside this one: said where it is installed, not taught to the model at runtime
    own = install.own_memory(options.agent, homes[options.agent]) if options.action == "install" else None
    if own:
        done = {**done, "own_memory": f"turn off its own memory: {own}"}
    return _offered(data_dir, done) if options.action == "install" else done


def _offered(data_dir: Path, done: dict) -> dict:
    """*done* with what the agent that runs this is to ask the user about the daily review, until they answered."""
    from . import daily

    told = daily.offer(data_dir)
    return {**done, "daily_review": told} if told else done


def _daily(options) -> dict:
    from . import daily

    data_dir = _dir(options)
    if bool(options.read) != bool(options.by):
        raise ValueError("--read and --by go together: whose records, and which agent does the review")
    if options.read:
        return daily.allow(data_dir, options.read, options.by)
    if options.list:
        return daily.laid_out(data_dir, options.list)
    if options.said:
        return daily.since_last(data_dir, options.tidy)
    return (daily.off if options.off else daily.job if options.job else daily.about)(data_dir)


def _homes(options) -> tuple[Path, Path]:
    from .adapters import install

    return install.codex_home(options.codex_home), install.hermes_home(options.hermes_home)


def _migrate(options) -> dict:
    from . import migrate

    if options.from_hermes:
        found = migrate.from_hermes(options.from_hermes)
        return migrate.migrate(options.source or found["database"], _dir(options), updates=found["updates"],
                               skipped=found["skipped"], export_json=options.json)
    if not options.source:
        raise ValueError("name the store file to migrate, or --from-hermes <profile>")
    return migrate.migrate(options.source, _dir(options), export_json=options.json)


def _doctor(options):
    from . import doctor

    report = doctor.examine(_dir(options), *_homes(options), fix=options.fix)
    return report, 0 if report["ok"] else PROBLEMS


def _setup(options):
    from . import firstrun

    from .adapters import install

    codex_home, hermes_home = _homes(options)
    if (options.embedding_model or options.reranker_model or options.reranker_adapter
            or options.reranker_profile != "instinct-2b-int8") and not options.semantic_python:
        raise ValueError("--embedding-model, --reranker-model, --reranker-adapter and --reranker-profile "
                         "go with --semantic-python")
    if bool(options.reranker_adapter) != bool(options.reranker_model):
        raise ValueError("--reranker-model and --reranker-adapter must be passed together for Instinct 2B")
    # -I: the sidecar's Python takes nothing from the directory it is started in or from PYTHON* variables
    command = [str(options.semantic_python), "-I", "-B", "-u", "{server}"] if options.semantic_python else None
    report = firstrun.run(_dir(options), source=options.migrate, from_hermes=options.from_hermes,
                          codex_home=codex_home, hermes_home=hermes_home, agents=not options.no_agents,
                          opencode_home=install.opencode_home(options.opencode_home), dsh_home=install.dsh_home(),
                          zcode_config=install.zcode_config(_dir(options)), claude_home=install.claude_home(_dir(options), options.claude_home),
                          write_test=not options.no_write_test, sidecar_command=command,
                          embedding_model=options.embedding_model, reranker_model=options.reranker_model,
                          reranker_adapter=options.reranker_adapter, reranker_profile=options.reranker_profile)
    # the store and the adapters are set up either way; the semantic recall that was asked for is not
    return report, PROBLEMS if report["models"].get("sidecar", {}).get("problem") else 0


def _ui(options) -> dict:
    import webbrowser

    service = client.ensure(_dir(options))
    address = f"{service['url']}/ui"
    opened = not options.no_open and webbrowser.open(f"{address}#{service['token']}")
    # the token is not printed unless asked for: a terminal keeps what it showed
    return {"url": f"{address}#{service['token']}" if options.print_url else address, "opened": bool(opened)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agents-memory-ledger", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=__version__)
    where = argparse.ArgumentParser(add_help=False)
    where.add_argument("--data-dir", type=Path, help="the data directory (default: AGENTS_MEMORY_LEDGER_DIR, else the "
                                                     "platform's application data directory)")
    where.add_argument("--codex-home", type=Path, help="Codex's settings directory (default: CODEX_HOME, ~/.codex)")
    where.add_argument("--hermes-home", type=Path, help="the Hermes profile (default: HERMES_HOME, ~/.hermes)")
    where.add_argument("--opencode-home", type=Path, help="OpenCode's configuration directory "
                                                          "(default: XDG_CONFIG_HOME/opencode, ~/.config/opencode)")
    commands = parser.add_subparsers(dest="command", required=True)

    command = commands.add_parser("service", parents=[where], help="run, start or stop the memory service")
    command.add_argument("action", choices=["run", "start", "stop"],
                         help="run: in this terminal; start: in the background, if not running; stop: and wait")
    command.set_defaults(run=_service)
    command = commands.add_parser("status", parents=[where], help="the service, the store and the connected agents")
    command.set_defaults(run=_status)
    command = commands.add_parser("config", parents=[where], help="the settings in effect and what is wrong with them")
    command.add_argument("--init", action="store_true", help="write memory.toml with the defaults if there is none")
    command.add_argument("--set", nargs=2, action="append", default=[], metavar=("NAME", "VALUE"),
                         help="write one setting into memory.toml, e.g. --set recall.semantic_timeout_ms 3000; "
                              "a running service takes it at its next start")
    command.set_defaults(run=_config)
    command = commands.add_parser("approve", parents=[where], help="for you, not for an agent: the changes your agents asked "
                                                                   "for and could not put to you, one by one")
    command.set_defaults(run=_approve)
    command = commands.add_parser("logs", parents=[where], help="the last lines of the service log")
    command.add_argument("-n", "--lines", type=int, default=50)
    command.set_defaults(run=_logs)
    command = commands.add_parser("agents", parents=[where],
                                  help="list, install or remove agent adapters, including Claude Code's memory hooks")
    command.add_argument("action", choices=["list", "install", "remove"],
                         help="list: what is registered and who is connected; install also repairs")
    command.add_argument("agent", nargs="?", choices=["codex", "hermes", "opencode", "zcode", "dsh", "claude-code",
                                                         "antigravity", "bridge"],
                         help="left out with install: every agent whose settings are on this machine (codex, hermes, "
                              "opencode, dsh, zcode, claude-code); antigravity is installed only when named. bridge (remove only): the older hermes_shared_memory entries in "
                              "Codex")
    command.add_argument("--dsh-home", type=Path, help="DeepSeek Harness' home (default: DSH_HOME, ~/.dsh)")
    command.add_argument("--antigravity-home", type=Path, help="Antigravity's configuration directory, where its "
                                                               "mcp_config.json and hooks.json are (default: ~/.gemini/config)")
    command.add_argument("--claude-home", type=Path, help="Claude Code configuration directory (CLAUDE_CONFIG_DIR or ~/.claude)")
    command.add_argument("--zcode-config", type=Path, help="ZCode's config file (default: the recorded path or "
                                                           "~/.zcode/cli/config.json)")
    command.add_argument("--tools", choices=["mcp", "plugin"],
                         help="install hermes: where Hermes gets the memory tools. mcp (default): this package's MCP "
                              "server, which asks about a write itself, in any Hermes. plugin: the provider, with "
                              "Hermes' approval prompt; needs a Hermes that carries approved_args")
    command.set_defaults(run=_agents)
    command = commands.add_parser("setup", parents=[where], help="settings, store, adapters and a first recall")
    command.add_argument("--claude-home", type=Path, help="Claude Code configuration directory")
    command.add_argument("--migrate", type=Path, metavar="STORE", help="bring this store file into the data directory")
    command.add_argument("--from-hermes", type=Path, metavar="PROFILE", help="migrate a Hermes profile's store and settings")
    command.add_argument("--no-agents", action="store_true", help="do not register adapters in Codex and Hermes")
    command.add_argument("--no-write-test", action="store_true", help="do not store and erase a probe fact")
    command.add_argument("--semantic-python", type=Path, metavar="PYTHON",
                         help="turn semantic recall on: a Python with torch and sentence-transformers, which the "
                              "service then runs the sidecar with; the lookup is timed and the wait for it set to fit")
    command.add_argument("--embedding-model", type=Path, metavar="DIR", help="the downloaded embedding model (bge-m3)")
    command.add_argument("--reranker-model", type=Path, metavar="DIR",
                         help="also turn the reranker on, with the pinned Instinct 2B base directory")
    command.add_argument("--reranker-adapter", type=Path, metavar="FILE",
                         help="bundled 24-layer Instinct 2B LoRA file (models/instinct-2b/adapter-24l-mlp-e2.safetensors)")
    command.add_argument("--reranker-profile", default="instinct-2b-int8",
                         choices=("instinct-2b-int8", "instinct-2b-bf16"),
                         help="Instinct 2B CUDA profile: instinct-2b-int8 (default, ~3.1 GiB VRAM) or "
                              "instinct-2b-bf16 (~6 GiB VRAM)")
    command.set_defaults(run=_setup)
    command = commands.add_parser("migrate", parents=[where], help="copy an existing store into the data directory")
    command.add_argument("source", nargs="?", type=Path, help="the store file (not needed with --from-hermes)")
    command.add_argument("--from-hermes", type=Path, metavar="PROFILE", help="a Hermes profile: its store and settings")
    command.add_argument("--json", action="store_true", help="also export the source's rows as JSON (fact text included)")
    command.set_defaults(run=_migrate)
    command = commands.add_parser("doctor", parents=[where], help="what is wrong, and the command that fixes it")
    command.add_argument("--fix", action="store_true", help="run the repairs that are safe unattended, then look again")
    command.set_defaults(run=_doctor)
    command = commands.add_parser("ui", parents=[where], help="open the settings page in the browser")
    command.add_argument("--no-open", action="store_true", help="start the service and print the address only")
    command.add_argument("--print-url", action="store_true", help="print the address with its token")
    command.set_defaults(run=_ui)
    command = commands.add_parser("recall", parents=[where], help="what a message recalls, through the service")
    command.add_argument("prompt")
    command.add_argument("--session", default="cli", help="a repeated session skips what it was just shown")
    command.add_argument("--direct", action="store_true", help="open the store in this process, without a service")
    command.set_defaults(run=_recall)

    command = commands.add_parser("daily", parents=[where], help="once a day, what the user said that may be worth "
                                                                 "storing: what to ask them, and the task to set up")
    command.add_argument("--read", metavar="AGENTS", help="the user said yes: whose session records may be read, "
                                                          "comma separated")
    command.add_argument("--by", metavar="AGENT", help="with --read: the connected agent that does it on a schedule")
    which = command.add_mutually_exclusive_group()
    which.add_argument("--off", action="store_true", help="the user said no, or wants it stopped")
    which.add_argument("--job", action="store_true", help="the task, for the agent that schedules it")
    which.add_argument("--said", action="store_true", help="what the user said since the last look, for the task; "
                                                           "once a week the stored facts too")
    which.add_argument("--list", type=Path, metavar="FILE", help="the review's answer in FILE, laid out for the user")
    command.add_argument("--tidy", action="store_true", help="with --said: the stored facts now, not once a week")
    command.set_defaults(run=_daily)

    handoff_face.add(commands)

    command = commands.add_parser("stats", help="row counts of a fact store file, read-only, no fact text")
    command.add_argument("database", type=Path)
    command.set_defaults(run=lambda o: backup.stats(o.database))
    command = commands.add_parser("backup", help="a restorable copy of a fact store file, read-only on the source")
    command.add_argument("database", type=Path)
    command.add_argument("--out", type=Path, required=True, help="directory for the copy and its report")
    command.add_argument("--json", action="store_true", help="also export every row as JSON (fact text included)")
    command.set_defaults(run=lambda o: backup.backup(o.database, o.out, export_json=o.json))
    command = commands.add_parser("restore", help="put a backup back; stop the service and the agents first")
    command.add_argument("backup", type=Path)
    command.add_argument("database", type=Path)
    command.set_defaults(run=_restore)

    options = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")  # fact text on a Windows console
    try:
        result = options.run(options)
        result, code = result if isinstance(result, tuple) else (result, 0)
        print(result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, indent=2))
        return code
    except Exception as exc:  # noqa: BLE001 - the one place a failure becomes the exit code and a JSON error
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
