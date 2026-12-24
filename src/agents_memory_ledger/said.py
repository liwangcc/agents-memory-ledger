"""What the user typed to their agents, read from the session records the agents keep on this machine: for the daily
review (daily.py), and only from the agents the user allowed there. Read-only, and nothing leaves this machine here.

Only a person's own words count. Left out: what a host puts into a message (user_input.clean), pastes, tool results,
the messages one agent sends another, scheduled runs, and any message with a credential in it. A long message is a
paste more often than speech, so it is cut to its two ends.

DeepSeek Harness is not read: no record of its own was at hand to check a reader against."""
from __future__ import annotations

import json
import os
import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from datetime import datetime
from pathlib import Path

from . import user_input
from .adapters.hosts import antigravity, claude_code, codex, hermes, zcode
from .adapters.hosts.common import installed

LONGEST = 600  # characters of one message
MOST = 30_000  # characters in all, the latest kept: about 20,000 tokens at worst, a usual day is a tenth of it
_PASTE = re.compile(r"<pasted_content[^>]*>.*?</pasted_content[^>]*>|<(command-\w+|local-command-\w+|ide_\w+)>.*?</\1>|"
                    r"\[Image #\d+\]|\[Request interrupted[^\]]*\]", re.S)
# Codex puts the files a message names before its text
_ATTACHED = re.compile(r"\A# Files mentioned by the user:.*?^## My request for Codex:\s*", re.S | re.M)
_NOT_TYPED = ("<", "Caveat:", "[SYSTEM", "This session is being continued")  # Claude Code, where no origin is given
_UNATTENDED = {"cron", "subagent", "tool", "oneshot"}  # Hermes' sources that no person types into


def _lines(path: Path, needed: str) -> Iterator[dict]:
    with path.open(encoding="utf-8", errors="replace") as file:
        for line in file:
            if needed in line:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue  # the line being written now


def _recent(paths, since: float) -> list[Path]:
    return sorted(path for path in paths if path.stat().st_mtime >= since)


def _time(text: str) -> float:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def _text(content, kind: str) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(part.get("text") or "" for part in content or () if part.get("type") == kind)


def _claude_code(home: Path, since: float) -> Iterator[tuple]:
    for path in _recent(home.glob("projects/*/*.jsonl"), since):
        for record in _lines(path, '"user"'):
            origin = record.get("origin")
            origin = origin.get("kind") if isinstance(origin, dict) else origin
            content = (record.get("message") or {}).get("content")
            if (record.get("type") != "user" or origin not in (None, "human")
                    or any(record.get(key) for key in ("isMeta", "isSidechain", "isCompactSummary",
                                                       "isVisibleInTranscriptOnly"))
                    or isinstance(content, list) and any(part.get("type") == "tool_result" for part in content)):
                continue
            text = _text(content, "text")
            if origin is None and text.lstrip().startswith(_NOT_TYPED):
                continue
            yield _time(record["timestamp"]), record.get("sessionId", path.stem), record.get("cwd", ""), text


def _codex(home: Path, since: float) -> Iterator[tuple]:
    for path in _recent(home.glob("sessions/*/*/*/rollout-*.jsonl"), since):
        session, folder = path.stem, ""
        for record in _lines(path, '"type"'):
            told = record.get("payload") or {}
            if record.get("type") == "session_meta":
                source = told.get("source")
                if not isinstance(source, str) or source == "exec":  # a subagent's session, or a program's
                    break
                session, folder = told.get("id", session), told.get("cwd", "")
            elif record.get("type") == "response_item" and told.get("role") == "user":
                yield _time(record["timestamp"]), session, folder, _text(told.get("content"), "input_text")


def _database(path: Path):
    return closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=5))


def _hermes(home: Path, since: float) -> Iterator[tuple]:
    if not (home / "state.db").is_file():
        return
    with _database(home / "state.db") as db:
        has = {table: {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
               for table in ("messages", "sessions")}
        # an older Hermes has fewer columns. active 0 with compacted 1: summarised since, and said all the same
        tests = [test for column, test in (
            ("display_kind", "m.display_kind IS NULL"), ("observed", "m.observed = 0"),
            ("_compressed_summary", "m._compressed_summary = 0"),
            ("compacted", "(m.active = 1 OR m.compacted = 1)")) if column in has["messages"]]
        rows = db.execute(
            f"SELECT m.timestamp, m.session_id, {'s.cwd' if 'cwd' in has['sessions'] else 'NULL'}, m.content, s.source "
            f"FROM messages m JOIN sessions s ON s.id = m.session_id "
            f"WHERE {' AND '.join(['m.role = ?', 'm.timestamp >= ?', *tests])}", ("user", since)).fetchall()
    for at, session, folder, content, source in rows:
        if source not in _UNATTENDED:
            yield at, session, folder or "", content if isinstance(content, str) else ""


def _opencode_store(path: Path, since: float) -> Iterator[tuple]:
    """OpenCode's store, which ZCode's is made after."""
    if not path.is_file():
        return
    with _database(path) as db:
        rows = db.execute(
            "SELECT m.time_created, m.session_id, s.directory, m.data, p.data FROM part p "
            "JOIN message m ON m.id = p.message_id JOIN session s ON s.id = m.session_id "
            "WHERE s.parent_id IS NULL AND m.time_created >= ? ORDER BY p.time_created",
            (int(since * 1000),)).fetchall()
    for at, session, folder, message, part in rows:
        message, part = json.loads(message), json.loads(part)
        if message.get("role") == "user" and part.get("type") == "text" and not (
                part.get("synthetic") or message.get("synthetic")):
            yield at / 1000, session, folder or "", part.get("text") or ""


def _zcode(config: Path, since: float) -> Iterator[tuple]:
    return _opencode_store(config.parent / "db" / "db.sqlite", since)


def _opencode(home: Path, since: float) -> Iterator[tuple]:
    return _opencode_store(home / "opencode.db", since)


def _antigravity(home: Path, since: float) -> Iterator[tuple]:
    records = home.parent / "antigravity" / "brain"
    for path in _recent(records.glob("*/.system_generated/logs/transcript.jsonl"), since):
        for record in _lines(path, "USER_EXPLICIT"):
            if record.get("source") == "USER_EXPLICIT" and record.get("type") == "USER_INPUT":
                yield _time(record["created_at"]), path.parents[2].name, "", str(record.get("content") or "")


_READERS = {"codex": _codex, "hermes": _hermes, "antigravity": _antigravity, "zcode": _zcode, "opencode": _opencode,
            "claude-code": _claude_code}
AGENTS = tuple(_READERS)


def homes(data_dir: Path) -> dict[str, Path]:
    """Where each agent's records are: under the directory its adapter was installed into, else its usual place."""
    known = installed(data_dir)
    share = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return {"codex": codex.codex_home(known.get("codex")), "hermes": hermes.hermes_home(known.get("hermes")),
            "antigravity": antigravity.antigravity_home(known.get("antigravity")),
            "zcode": zcode.zcode_config(data_dir), "opencode": share / "opencode",
            "claude-code": claude_code.claude_home(data_dir)}


def here(data_dir: Path) -> list[str]:
    """The agents that have records on this machine."""
    marks = {"codex": "sessions", "hermes": "state.db", "antigravity": "../antigravity/brain",
             "zcode": "../db/db.sqlite", "opencode": "opencode.db", "claude-code": "projects"}
    return [agent for agent, home in homes(data_dir).items() if Path(os.path.normpath(home / marks[agent])).exists()]


def gather(data_dir: Path, agents, since: float, until: float, secret, skip: str = "") -> dict:
    """What was typed to *agents* from *since* to *until* (seconds), by conversation, in order. *secret*: whether a text
    holds a credential. *skip*: a mark of messages that are not the user's (the review's own job, given to an agent as a
    message). A reader that fails is named under "unread" and does not stop the others."""
    found, unread, seen, withheld = [], {}, set(), 0
    for agent in agents:
        try:
            for at, session, folder, raw in _READERS[agent](homes(data_dir)[agent], since):
                if not since <= at < until or skip and skip in raw:
                    continue
                text = user_input.clean(_PASTE.sub("", _ATTACHED.sub("", raw))).strip()
                if not text or text.startswith("/") or (at, text) in seen:  # resuming a session copies its records
                    continue
                seen.add((at, text))
                if secret(raw):
                    withheld += 1
                    continue
                found.append((at, agent, session, folder, user_input.ends(text, LONGEST)))
        except (OSError, ValueError, KeyError, TypeError, AttributeError, sqlite3.Error) as failed:
            unread[agent] = f"{type(failed).__name__}: {failed}"
    found.sort(key=lambda one: one[0], reverse=True)
    kept, size = [], 0
    for one in found:
        size += len(one[4])
        if size > MOST:
            break
        kept.append(one)
    talks: dict = {}
    for at, agent, session, folder, text in reversed(kept):
        project = re.split(r"[\\/]", folder.rstrip("\\/"))[-1]
        talk = talks.setdefault((agent, session), {"agent": agent, "project": project, "said": []})
        talk["said"].append([datetime.fromtimestamp(at).strftime("%m-%d %H:%M"), text])
    return {"talks": list(talks.values()), "messages": len(kept),
            **({"older_left_out": len(found) - len(kept)} if len(found) > len(kept) else {}),
            **({"with_credentials_left_out": withheld} if withheld else {}), **({"unread": unread} if unread else {})}
