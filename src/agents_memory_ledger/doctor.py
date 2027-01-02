"""What is wrong with an installation and what to run about it: settings, the store and its search indexes, the
service, the agents' registrations, the semantic sidecar, and who else can reach the data directory. Each finding
names one command; fix=True runs the repairs that are safe unattended (re-registering an adapter, rebuilding a
search index) and looks again."""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import os
import re
import sqlite3
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path

from . import __version__, backup, client, lifecycle, mapped, sidecar
from . import config as settings
from .adapters import install

_INDEXES = ("facts_fts", "fact_versions_fts")
_OWN_ACCOUNTS = {"SY", "BA", "OW", "CO"}  # SYSTEM, Administrators, the owner, the creator
# A question of the length people write (about 200 characters): a lookup's time grows with the message.
_PROBE = ("Agent memory doctor, timing one lookup: where do we keep the spare key of the greenhouse, and who was the "
          "last person to borrow it before the weekend when the gardeners came by to repair the irrigation line?")
_TURN = 5  # the facts one recall shows at most: what the judge reads in a turn


def _rebuild(database: Path, table: str) -> None:
    with closing(sqlite3.connect(database, timeout=30)) as conn:
        conn.execute(f"INSERT INTO {table}({table}) VALUES('rebuild')")
        conn.commit()


def _store(config, note) -> None:
    database = config.file(config.values["storage"]["database"])
    if not database.is_file():
        note("store", "warning", f"There is no fact store at {database} yet: it is created when the service first "
                                 "starts, or by a migration.", "agents-memory-ledger service start")
        return
    put_back = f'agents-memory-ledger service stop, then agents-memory-ledger restore <a backup from {config.data_dir / "backups"}> "{database}"'
    if backup.unreadable(database):
        note("store", "error", "SQLite cannot read the fact store: the file is damaged or is not a database. "
                               "Restoring sets the damaged file aside and keeps it.", put_back)
        return
    with closing(sqlite3.connect(database, timeout=10, isolation_level=None)) as conn:
        result = conn.execute("PRAGMA quick_check").fetchone()[0]
        if result != "ok":
            note("store", "error", f"SQLite reports damage in the fact store ({str(result)[:120]}).", put_back)
            return
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        for table in (t for t in _INDEXES if t in tables):
            conn.execute("BEGIN")
            try:
                conn.execute(f"INSERT INTO {table}({table}, rank) VALUES('integrity-check', 1)")
            except sqlite3.DatabaseError:
                note(f"index.{table}", "error", f"The search index {table} no longer matches the facts: search and "
                                                "recall miss some of them.", "agents-memory-ledger doctor --fix",
                     lambda table=table: _rebuild(database, table))
            finally:
                conn.execute("ROLLBACK")
        if "fact_files" in tables:  # a document a fact points to that is not where it was
            for fact, path in conn.execute("SELECT fact_id, path FROM fact_files ORDER BY fact_id"):
                if not Path(path).is_file():
                    note("document.file", "warning", f"Fact #{fact} points to a document that is gone: {path}.",
                         "ask an agent to point the fact at where the file is now, or to take the pointer off")
    kept = mapped.rejected(config.data_dir) if config.values["storage"]["mapped_facts"] else []
    if kept:
        note("facts.rejected", "warning",
             f"{len(kept)} change{'' if len(kept) == 1 else 's'} to fact files {'was' if len(kept) == 1 else 'were'} "
             f"not saved; what was not saved is kept in {kept[0].parent} for {mapped.KEEP_DAYS} days.",
             "read them, make the changes that still matter again in the facts' files, then delete them")


def _service(config, note) -> None:
    data_dir = config.data_dir
    running, service = lifecycle.running(data_dir), client.find(data_dir)
    if running and not service:
        note("service", "error", "A service process holds this data directory but does not answer.",
             "agents-memory-ledger logs")
    if not service:
        return
    port = int(service["url"].rsplit(":", 1)[1])
    if config.values["service"]["port"] == "auto" and port != lifecycle.DEFAULT_PORT:
        note("service.port", "info", f"The service listens on port {port} because {lifecycle.DEFAULT_PORT} was taken. "
                                     "Clients read the port from service.json: nothing to change.")
    if service.get("version") != __version__:
        note("service.version", "warning", f"The running service is version {service.get('version')}, the installed "
                                           f"program {__version__}.", "agents-memory-ledger service stop")
    report = client.call(service, "GET", "/v1/diagnostics")[1]
    late = config.values["lifecycle"]["heartbeat_seconds"] * 2
    for connected in report.get("clients", []):
        if connected["last_seen_seconds"] > late:
            note("heartbeat", "warning", f"{connected['agent']} has not been heard from for "
                                         f"{connected['last_seen_seconds']:.0f} seconds and will be dropped soon.")
    if report.get("semantic", {}).get("degraded"):
        note("recall", "warning", "The last recall that had semantic work to do went without some of it; the "
                                  "recall lines of the log say why (degraded=...).", "agents-memory-ledger logs")


# what comes of a file that cannot be read, holds no TOML or JSON, or holds another shape than its agent writes
_UNREADABLE = (OSError, ValueError, AttributeError, TypeError, RecursionError)


def _agents(config, codex_home: Path, hermes_home: Path, note) -> None:
    data_dir = config.data_dir

    def look(agent: str, name: str, step, home: Path) -> dict | None:
        """step(data_dir, home), or None once the reason is noted (_UNREADABLE). Installing would fail on it too, and the
        other agents are looked at all the same."""
        try:
            return step(data_dir, home)
        except _UNREADABLE as exc:
            note(agent, "error", f"{name}: {install.why(exc)}.", f"correct the files in {home}")
            return None

    # what was installed from here: its absence is a loss, not a choice
    wanted = look("agents", "What was installed", lambda where, _: install.installed(where, strict=True), data_dir) or {}
    if not wanted:
        with contextlib.suppress(OSError, RecursionError):
            wanted = install.installed(data_dir)  # what of it can be read
    if (kept := Path(data_dir) / "agents.json.unreadable").is_file():
        note("agents", "warning", f"What was installed for the agents could once not be read and was begun anew. It is kept in {kept}: "
                                  "an agent that is named there alone is not looked at here.",
             f"install it once more (agents-memory-ledger agents install ...), then delete {kept}")
    by_mcp = []  # the agents whose memory tools come from this package's MCP server
    status = look("codex", "Codex", install.codex_status, codex_home) if codex_home.is_dir() else None
    if status:
        by_mcp += ["Codex"] * (status["mcp_server"] != "missing")
        whole = status["mcp_server"] == "installed" and status["hook"]
        if not whole and ("codex" in wanted or status["mcp_server"] != "missing" or status["hook"]):
            lost = ", ".join(install.codex_hooks_lost(data_dir, codex_home))
            note("codex", "error", "Codex's registration of the memory adapter is gone, incomplete or out of date "
                                   + (f"(hooks: {lost}) " if lost else "") +
                                   "(another tool may have rewritten Codex's settings). After the repair, restart "
                                   "Codex; if /hooks shows the memory hooks as untrusted, trust them again, or there "
                                   "is no recall before a turn and no word of changed facts after a tool.",
                 "agents-memory-ledger agents install codex", lambda: install.install_codex(data_dir, codex_home))
        elif not whole:
            note("codex", "warning", "Codex is installed but the memory adapter is not registered in it.",
                 "agents-memory-ledger agents install codex")
        if status["older_bridge_registered"] and status["mcp_server"] != "missing":
            note("codex.bridge", "warning", "The older hermes_shared_memory bridge is registered beside the adapter: "
                                            "every turn recalls twice.", "agents-memory-ledger agents remove bridge")
        step = install.own_memory("codex", codex_home)
        if step and status["mcp_server"] != "missing":
            note("codex.memories", "warning", "Codex's own memories feature is on beside the shared memory: the "
                                              "model has two places to keep a fact and may use either.",
                 f"{step}; then restart Codex")
    status = look("hermes", "Hermes", install.hermes_status, hermes_home) if hermes_home.is_dir() else None
    if status:
        active = status["active_provider"] == install.PLUGIN
        if status["plugin"] == "differs" or (status["plugin"] == "missing" and (active or "hermes" in wanted)):
            note("hermes", "error", "The Hermes profile's copy of the memory provider is missing or out of date.",
                 "agents-memory-ledger agents install hermes", lambda: install.install_hermes(data_dir, hermes_home))
        elif status["plugin"] == "missing":
            note("hermes", "warning", "Hermes is installed but the memory provider is not in this profile.",
                 "agents-memory-ledger agents install hermes")
        elif not active:
            note("hermes.provider", "warning", f"The provider is installed, but Hermes still uses "
                                               f"{status['active_provider'] or 'its default memory'}.",
                 install.hermes_provider_step(hermes_home))
        tools, server = status["tools"], status["mcp_server"]
        by_mcp += ["Hermes"] * (status["plugin"] == "installed" and tools == "mcp")
        entry = f"the {install.SERVER} entry of mcp_servers in {hermes_home / 'config.yaml'}"
        if status["plugin"] == "installed" and tools == "mcp" and server != "installed":
            note("hermes.tools", "warning",
                 (f"{entry} is missing, so Hermes has no Agents' Memory Ledger tools." if server == "missing"
                  else f"{entry} differs from this installation. Hermes may be using a different data directory."),
                 install.hermes_copy_step(data_dir, hermes_home, replace=server == "differs") + "; then restart Hermes")
        elif status["plugin"] == "installed" and tools == "plugin" and server != "missing":
            note("hermes.tools", "warning", f"Hermes has the memory tools twice: from the provider and from {entry}.",
                 "take that entry out, or agents-memory-ledger agents install hermes --tools mcp; then restart Hermes")
        step = install.own_memory("hermes", hermes_home)
        if step and status["plugin"] == "installed":
            note("hermes.memory", "warning", "Hermes' own MEMORY.md and USER.md are on beside the shared memory "
                                             "(Hermes keeps them on beside any memory provider): the model has two "
                                             "places to keep a fact and may use either.",
                 f"{step}; then restart Hermes")
    if "opencode" in wanted:  # OpenCode is looked at where its plugin was installed from here
        home = Path(wanted["opencode"])
        status = look("opencode", "OpenCode", install.opencode_status, home)
        if status and status["plugin"] != "installed":
            note("opencode", "error", "OpenCode's copy of the memory plugin is missing or out of date: without it "
                                      "OpenCode has no memory tools and no recall.",
                 "agents-memory-ledger agents install opencode", lambda: install.install_opencode(data_dir, home))
        by_mcp.append("OpenCode")
    if "dsh" in wanted:  # likewise DeepSeek Harness: its plugin's copy, and the patch lines that mount it
        dsh = Path(wanted["dsh"])
        status = look("dsh", "DeepSeek Harness", install.dsh_status, dsh)
        if status and status["plugin"] != "installed":
            note("dsh", "error", "DeepSeek Harness' copy of the memory plugin is missing or out of date.",
                 "agents-memory-ledger agents install dsh", lambda: install.install_dsh(data_dir, dsh))
        if status and status["patch"] != "installed":
            note("dsh.patch", "warning", "No cordis.patch.yml of DeepSeek Harness mounts the memory MCP server and "
                                         "plugin as installed from here: dsh has no memory tools and no recall.",
                 f"copy {Path(data_dir) / install.DSH_PATCH} into {dsh / 'cordis.patch.yml'}; then restart dsh")
        by_mcp.append("DeepSeek Harness")
    if "claude-code" in wanted:
        claude = Path(wanted["claude-code"])
        try:
            status = install.claude_code_status(data_dir, claude)
        except _UNREADABLE as exc:
            note("claude-code", "error", install.why(exc), f"correct {claude / 'settings.json'}")
        else:
            issues = [f"{event}: {state}" for event, state in status["events"].items() if state != "installed"]
            if issues:
                note("claude-code", "error", f"{status['settings']}: " + "; ".join(issues),
                     f'agents-memory-ledger agents install claude-code --claude-home "{claude}"',
                     lambda: install.install_claude_code(data_dir, claude))
            if status["disabled"]:
                note("claude-code.disabled", "error", f"{status['settings']}: disableAllHooks is true; Ledger hooks are disabled.",
                     "Enable hooks in Claude Code if intended.")
    if "zcode" in wanted:  # ZCode's before-turn and after-tool hooks, in the config they were installed into from here
        config = Path(wanted["zcode"])
        try:
            _, problems = install.zcode_hook_check(data_dir, config)
        except _UNREADABLE as exc:  # no JSON, or hooks of another shape: installing would fail on it too
            note("zcode", "error", f"ZCode: {install.why(exc)}.", f"correct {config}")
        else:
            if problems:
                note("zcode", "error", f"ZCode [{config}]: {'; '.join(problems)}.",
                     "agents-memory-ledger agents install zcode", lambda: install.install_zcode(data_dir, config))
    if "antigravity" in wanted:  # its MCP server and its hooks, in the directory they were installed into
        home = Path(wanted["antigravity"])
        try:
            status = install.antigravity_status(data_dir, home)
        except _UNREADABLE as exc:  # not JSON, or paths its hook cannot take: installing would fail on it too
            note("antigravity", "error", f"Antigravity [{home}]: {install.why(exc)}.", f"correct {home}")
        else:
            lost = [f"{part} {status[part]}" for part in ("mcp_server", "hook") if status[part] not in ("installed", "outdated")]
            if lost or status["hook"] == "outdated":
                note("antigravity", "error" if lost else "warning", f"Antigravity [{home}]: " + (
                         "; ".join(lost) if lost else "its hooks are an older version's. Recall works as before; the update adds the one "
                         "after a tool, which looks up what the agent does") + ". After the repair, restart Antigravity.",
                     f'agents-memory-ledger agents install antigravity --antigravity-home "{home}"',
                     lambda: install.install_antigravity(data_dir, home))
        by_mcp.append("Antigravity")
    if by_mcp and importlib.util.find_spec("mcp") is None:
        note("adapter.mcp", "error", "The memory tools' MCP server cannot start: the mcp package is not installed in "
                                     f"{sys.executable}. Until it is, {' and '.join(by_mcp)} have no memory tools.",
             f'"{sys.executable}" -m pip install "mcp>=2,<3"')


def _taught(folder: Path) -> bool:
    """Whether *folder* has the hs-rerank-1 that picks for Instinct 4B, by its smallest file: the sidecar checks them all."""
    from .engine.semantic.chosen import TAUGHT
    try:
        return hashlib.sha256((folder / "config.json").read_bytes()).hexdigest() == TAUGHT["config.json"]
    except OSError:
        return False


def _models(config, note) -> None:
    embedding, reranker = config.values["models"]["embedding"], config.values["models"]["reranker"]
    if reranker["enabled"] and reranker["model"] and not config.file(reranker["model"]).exists():
        note("models.reranker", "error", f"The reranker model directory {config.file(reranker['model'])} does not exist.",
             f'edit {config.path}: point [models.reranker] model at the model directory, or set enabled = false')
    if reranker["enabled"] and reranker["adapter"] and not config.file(reranker["adapter"]).exists():
        note("models.reranker", "error", f"The adapter {config.file(reranker['adapter'])} does not exist.",
             f"edit {config.path}: point [models.reranker] adapter at it, or leave it empty")
    chooses = reranker["enabled"] and reranker["profile"] == sidecar.INSTINCT_4B  # hs picks what it reads, for every message
    if chooses and not config.file(reranker["wide_hs"]).exists():
        note("models.reranker.wide_hs", "error", f"The hs-rerank-1 directory {config.file(reranker['wide_hs'])} does not exist, and "
                                                 "Instinct 4B does not load without it.",
             f"edit {config.path}: point [models.reranker] wide_hs at it")
    elif chooses and not _taught(config.file(reranker["wide_hs"])):
        note("models.reranker.wide_hs", "error", "The hs-rerank-1 that Instinct 4B is set up with is not the one that was taught for it "
                                                 "(the public one is not), and Instinct 4B does not load with another.",
             f"edit {config.path}: point [models.reranker] wide_hs at the one that came with Instinct 4B")
    if embedding["mode"] != "local":
        return
    managed = bool(embedding["command"])  # the service runs the sidecar: it comes and goes with the service
    if managed and not config.file(embedding["model"]).exists():
        note("models.embedding", "error", f"The embedding model directory {config.file(embedding['model'])} does "
                                          "not exist: the sidecar the service starts cannot load it.",
             f"edit {config.path}: point [models.embedding] model at the model directory")
        return
    url, output = sidecar.address(config), config.data_dir / sidecar.OUTPUT
    service = client.find(config.data_dir)
    seen = sidecar.state(config)  # asked here and now: only this leads to requests for work, below
    if seen["state"] == "absent" and service:  # nothing answers: the service knows whether its sidecar is loading
        known = client.call(service, "GET", "/v1/health")[1].get("semantic", seen)
        if known.get("state") in ("ready", "indexing"):
            # the service saw it a moment ago; what answers there next may be another store's sidecar
            note("models.embedding", "warning", f"The sidecar at {url} did not answer just now, though the service "
                                                "saw it serving a moment ago: nothing was checked or timed. Run "
                                                "agents-memory-ledger doctor again.")
            return
        seen = known
    state = seen.get("state")
    restart = "agents-memory-ledger service stop (the next client starts the service and its sidecar)"
    by_hand = ("agents-memory-ledger setup --semantic-python <a Python with torch and sentence-transformers> "
               "--embedding-model <the model directory> (the service then runs the sidecar)")
    if state == "starting":
        note("models.embedding", "warning", "The semantic sidecar is loading its models (about half a minute): recall "
                                            f"is lexical until it is ready. If this lasts minutes, see {output}.")
    elif state == "failed":
        note("models.embedding", "error", f"The semantic sidecar does not serve ({seen.get('detail')}): recall is "
                                          f"lexical only. What it printed is in {output}.", restart)
    elif state == "incompatible":
        replace = f"stop the sidecar now at {url}"
        note("models.embedding", "error", f"The sidecar at {url} cannot be used: {sidecar.INCOMPATIBLE}. Recall is "
                                          "lexical only.",
             f"{replace} if this service did not start it; use {{server}} as the script in "
             f"[models.embedding] command; then {restart}" if managed else f"{replace}, then {by_hand}")
    elif state == "foreign":
        note("models.embedding", "error", f"The sidecar at {url} indexes another fact store, or does not say which: "
                                          "recall does not use it and stays lexical.",
             f"agents-memory-ledger config --set models.embedding.url http://127.0.0.1:<a free port>, then {restart}"
             if managed else by_hand)
    elif state == "absent" and not managed:
        note("models.embedding", "error", f"Semantic recall is on, but no sidecar answers at {url}: recall is "
                                          "lexical only.", by_hand)
    elif state == "absent" and service:  # with no service running there is nothing to miss: it starts the sidecar
        note("models.embedding", "error", "The running service has no semantic sidecar: its command could not be "
                                          "started, or was set after the service started. Recall is lexical only.",
             f"{restart}; if it stays, agents-memory-ledger logs")
    elif state in ("ready", "indexing"):
        if config.values["recall"]["explicit_wide"] and reranker["wide_hs"] and not chooses and (
                seen.get("wide_prefilter" if reranker["enabled"] else "wide_profile") != "hs-rerank-1"):
            note("models.reranker.wide_hs", "warning", "The sidecar did not load hs-rerank-1 for explicit search.",
                 restart if managed else by_hand)
        if reranker["enabled"] and not seen.get("judge_loaded"):
            note("models.reranker", "warning", "The reranker is on, but the sidecar runs without a judge model: recall "
                                               f"goes without it. What the sidecar printed is in {output}.",
                 restart if managed else by_hand)
        elif reranker["enabled"] and seen.get("judge_profile") != reranker["profile"]:
            note("models.reranker", "warning", "The running sidecar has a different reranker profile or cannot "
                 "confirm the selected Instinct profile.", restart if managed else by_hand)
        # What is not indexed yet is indexed now: a lookup timed while the sidecar indexes says nothing of a
        # lookup. Only the answer 0 means the index is whole; no answer is not that answer.
        store = seen["store_id"]
        missing = sidecar.lacking(url, store)
        if missing:
            missing = sidecar.lacking(url, store, index=True)
        if missing == 0:
            _speed(config, note, url, store, seen)
        elif missing:
            note("models.index", "warning", f"The sidecar is still indexing: {missing} of {seen.get('facts')} facts to "
                                            "go. Until then recall by meaning misses them (their words still find "
                                            "them) and lookups are slow, so nothing was timed. Run agents-memory-ledger "
                                            "doctor again in a minute.", measured={"index_lacks": missing})
        else:
            note("models.index", "warning", "The sidecar did not say whether its index is whole (it is busy, or "
                                            "it is no longer the sidecar of this store), so nothing was timed. Run "
                                            "agents-memory-ledger doctor again in a minute.")


def _speed(config, note, url: str, store: str, seen: dict) -> None:
    """One lookup, then one judged lookup, timed against how long recall waits for them, and said either way. A
    finding carries the numbers ("measured") and, when something has to change, the setting that does it ("set"):
    `setup --semantic-python` reports the one and writes the other."""
    budget, device = config.values["recall"]["semantic_timeout_ms"], seen.get("device") or "this machine"

    def said(what: str, took, allowed: int, give_up: dict, instead: str = "", **measured) -> int:
        """Note how what was timed fits the wait for it; *instead*: what else there is to do when no wait is long enough.
        Returns the wait that will apply."""
        if took is not None and took <= allowed:
            note("models.speed", "info", f"{what} on {device}; recall waits {allowed} ms for it.", measured=measured)
            return allowed
        fit = sidecar.budget_for(took)
        change = {"recall.semantic_timeout_ms": fit} if fit else give_up
        (name, value), = change.items()
        note("models.speed", "warning",
             f"{what} on {device}, and recall waits {allowed} ms for it: every message goes without it."
             + ("" if fit else f" No wait an agent allows ({settings.RECALL_LIMIT_MS} ms at most) is long enough.{instead}"),
             f"agents-memory-ledger config --set {name} {str(value).lower()}, then agents-memory-ledger service stop",
             set=change, measured=measured)
        return fit or allowed

    def lasted(took) -> str:
        return f"{took:.0f} ms" if took is not None else f"over {sidecar.PROBE_SECONDS:.0f} seconds"

    lookup, times = {"query": _PROBE, "tau": 0.99, "limit": 1}, []
    for _ in range(3):
        # Apart, and the slowest counts: on a CPU the sidecar gives its memory back after each request, and
        # lookups sent back to back took anything from 290 to 700 ms where spaced ones took 500 to 520.
        time.sleep(0.5)
        times.append(sidecar.timed(url, store, "/candidates", lookup))
        if times[-1][0] is None:  # not timed: the ones after it would say no more
            break
    # Only a request that was sent and waited out says the sidecar is slow. One that was not sent, broke off or
    # was refused is not a time: nothing is concluded from it and nothing is to be changed.
    untimed = {
        "foreign": (f"The sidecar at {url} stopped answering as this store's sidecar while it was being timed (it "
                    "was restarted, or another store's sidecar took the address)", "models.embedding"),
        "unanswered": ("The sidecar did not say in time which store it indexes (it is busy, or gone)", ""),
        "unready": ("The sidecar said its model is not loaded", "models.embedding"),
        "incompatible": ("The sidecar closed the connection after saying which store it indexes",
                         "models.embedding"),
        "dropped": ("The connection to the sidecar broke off during the test, before an answer came", ""),
        "error": ("The sidecar answered the test with an error", ""),
        "silent": (f"The sidecar did not answer the test within {sidecar.PROBE_SECONDS:.0f} seconds", ""),
    }

    def not_timed(what: str, why: str, check: str, **measured) -> None:
        said, about = untimed[why]
        note(about or check, "warning", f"{said}, so {what} was not timed and nothing is to be changed for it. What "
                                        f"the sidecar printed is in {config.data_dir / sidecar.OUTPUT}; run "
                                        "agents-memory-ledger doctor again.", measured=measured)

    took, why = times[-1] if times[-1][0] is None else (max(ms for ms, _ in times), "")
    if took is None:
        not_timed("a lookup", why, "models.speed")
        return
    budget = said(f"One semantic lookup takes {lasted(took)}", took, budget, {"models.embedding.mode": "off"},
                  lookup_ms=took and round(took), wait_ms=budget)
    if sidecar.budget_for(took) is None or not (config.values["models"]["reranker"]["enabled"] and seen.get("judge_loaded")):
        return
    try:  # the judge reads the facts a turn shows, five at most: time it on as many
        with closing(sqlite3.connect(config.file(config.values["storage"]["database"]), timeout=10)) as conn:
            ids = [row[0] for row in conn.execute(f"SELECT fact_id FROM facts ORDER BY fact_id DESC LIMIT {_TURN}")]
    except sqlite3.Error:
        ids = []
    allowed = max(budget, sidecar.judge_floor(config))
    if not ids:  # nothing for it to read: a request would come back without the model having judged anything
        note("models.speed", "info", "The reranker was not timed: the store holds no facts for it to read. Run "
                                     "agents-memory-ledger doctor again once it does.",
             set={"models.reranker.enabled": False}, measured={"judge_facts": 0, "judge_wait_ms": allowed})
        return
    # the 4B is asked as for a message (engine/semantic/chosen.py): what it reads is picked from the store, whatever is named here
    chooses = seen.get("judge_profile") == sidecar.INSTINCT_4B
    took, why = sidecar.timed(url, store, "/judge", {
        "query": _PROBE, "ids": ids, **({"choose": True, "message": _PROBE, "k": 15} if chooses else {"k": 10})})
    if took is None and why != "silent":  # judge_ms is left out: there is no time to give
        not_timed("the reranker", why, "models.reranker", judge_facts=len(ids), judge_wait_ms=allowed)
        return
    # "silent": sent to this store's sidecar, which answered three lookups a moment ago, and the whole of the
    # probe's time passed. That is a judge too slow for any wait (judge_ms is then null: it is more than that).
    turn = took if chooses else took and took * _TURN / len(ids)  # fewer facts than a turn shows: scaled up in a straight line
    what = (f"Instinct 4B takes {lasted(took)} for a message" if chooses else
            f"The reranker takes {lasted(took)} for a turn of {_TURN} facts" if len(ids) == _TURN else
            f"The reranker takes {lasted(took)} for the {len(ids)} fact{'s'[:len(ids) != 1]} the store holds (about "
            f"{lasted(turn)} for a turn of {_TURN}, estimated in a straight line from this sample)")
    lighter = " Instinct 2B is quicker: agents-memory-ledger setup with --reranker-profile instinct-2b-int8." if chooses else ""
    said(what, turn, allowed, {"models.reranker.enabled": False}, lighter, judge_ms=took and round(took),
         judge_facts=len(ids), judge_turn_ms=turn and round(turn), judge_wait_ms=allowed)


def _permissions(config, note) -> None:
    """Windows: accounts besides this one that the data directory lets in. The token file is protected on its
    own; the store and service.json take the directory's permissions."""
    if os.name != "nt" or not config.data_dir.is_dir():
        return
    try:
        with tempfile.TemporaryDirectory() as scratch:
            saved = Path(scratch) / "acl"
            lifecycle._windows_tool("icacls.exe", str(config.data_dir), "/save", str(saved))
            descriptor = saved.read_text(encoding="utf-16-le")
        mine = lifecycle.user_sid()
    except (OSError, RuntimeError, ValueError):
        return
    others = {entry.rsplit(";", 1)[1] for entry in re.findall(r"\((A;[^)]*)\)", descriptor)} - _OWN_ACCOUNTS - {mine}
    if others:  # said, not counted as a problem: accepted for this version (specification 9.4)
        note("permissions", "info", f"{len(others)} other accounts or sandboxes can open the files in "
                                    f"{config.data_dir}, the fact store included, without going through the "
                                    "service. The token file is protected on its own.", f'icacls "{config.data_dir}"')


def examine(data_dir: Path, codex_home: Path, hermes_home: Path, *, fix: bool = False) -> dict:
    findings, repairs = [], []

    def note(check: str, level: str, message: str, command: str = "", repair=None, **more) -> None:
        findings.append({"check": check, "level": level, "message": message, "fix": command, **more})
        if repair is not None:
            repairs.append((check, repair))

    try:
        config = settings.load(data_dir)
    except settings.ConfigError as exc:
        note("config", "error", str(exc), "agents-memory-ledger config")
    else:
        for warning in config.warnings:
            note("config", "warning", warning, "agents-memory-ledger config")
        for check in (_store, _service, _models, _permissions):
            check(config, note)
        _agents(config, codex_home, hermes_home, note)
    if fix and repairs:
        done, failed = [], {}
        for check, repair in repairs:
            try:
                repair()
                done.append(check)
            except (*_UNREADABLE, RuntimeError, sqlite3.Error) as exc:  # the others are repaired all the same
                failed[check] = f"The repair failed: {install.why(exc)}."
        report = examine(data_dir, codex_home, hermes_home)
        for finding in report["findings"]:
            if finding["check"] in failed:  # it is still there, and this is why
                finding["message"] += " " + failed.pop(finding["check"])
        more = [{"check": check, "level": "error", "message": why, "fix": ""} for check, why in failed.items()]
        return {**report, "findings": [*more, *report["findings"]], "ok": report["ok"] and not more,
                "errors": report["errors"] + len(more), "repaired": done}
    problems = [f for f in findings if f["level"] in ("error", "warning")]
    problems.sort(key=lambda f: f["level"] != "error")
    return {"ok": not any(f["level"] == "error" for f in findings),
            "errors": sum(f["level"] == "error" for f in findings),
            "warnings": sum(f["level"] == "warning" for f in findings),
            "fix": next((f["fix"] for f in problems if f["fix"]), ""), "findings": findings}
