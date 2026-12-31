"""The handoff box: pieces of work the user's main agent leaves for one other agent, and the answers that come back.
Not memory: its own folder and SQLite file, never embedded, recalled or kept. Off until the user names the main agent
(handoff.main in memory.toml). No service is needed: every caller opens the file, one transaction at a time.

What keeps two agents from chatting: only the main agent starts anything. Another agent answers a piece once and has
no words of its own but why it gave a piece back or left. One window per agent takes the work and hands every piece to
a new sub-agent, which reads it from a file: neither window reads what passes through.

Agents write to each other in English, as XML (the user's rule of 2026-12-30): the rules of a round, notes, and answers in
words. It is checked here, not only asked for. What somebody else wrote stays as it is: the material of a piece in any
language, and what is quoted, in a quote element. Answers that a script reads are JSON.

The times below are measured, not guessed: the project's own mailbox of 2026-12-26 to 12-29 (docs/HANDOFF.md) had 1,099
pieces, all answered. Half took 2.5 minutes, 99% under 13, one came after 235 and was still wanted; pieces waited up to
10 hours in the queue; the worker was silent for up to 160 minutes inside a round and 63 hours between two."""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
import sqlite3
import stat
import sys
import time
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from pathlib import Path
from xml.sax.saxutils import escape

from . import config as settings

FILE = "handoff.db"
FOLDERS = "handoff-folders.json"  # in the data directory: where the box has been, so that what was left there goes too
# Folders the box makes. The user may put it into a folder of theirs, so no name is one they would give, and nothing
# else in there is ever touched. GONE: on its way out. NEW: not finished yet, with the time it was begun.
ROUND, GONE, NEW = "handoff-round-", ".handoff-gone-", ".handoff-new-"
MINUTE, DAY = 60, 86400
LEASE = 20  # minutes a piece is out before it is handed out again; a late answer still counts when no other came first
TRIES = 5  # times a piece goes out before it is stuck and the main agent is told (the mailbox: 4 at most, then done)
AT_ONCE = 8  # pieces out at one agent: what its window can run as sub-agents at once
REST = 60 * MINUTE  # nothing new for this long: the window is told to stop asking (it would burn tokens on it)
ON_DUTY = 20 * MINUTE  # a window not heard for this long may be replaced by another one
FINISHED = 3 * DAY  # all answered and taken: deleted this long after the last step
SILENT, GRACE = 7 * DAY, 7 * DAY  # unfinished: paused after SILENT without a step, deleted GRACE after that was seen
REMEMBERED = 30 * DAY  # how long "it was deleted, and why" is kept, without the content
KEEP_DAYS = 30
MAX_JOBS, MAX_TEXT, MAX_RULES, MAX_ANSWER, MAX_IDS = 2000, 400_000, 100_000, 2_000_000, 500
MAX_TITLE, MAX_NOTE, MAX_NOTES, MAX_WHY = 80, 500, 20, 300
LISTED, INLINE = 50, 4000  # answers named by one take; characters of them it shows in place
ANSWERS = ("xml", "json", "jsonl")  # also the ending of the answer's file
# Letters of other scripts than Latin and Greek: a letter of theirs outside a quote is no English
_FOREIGN = re.compile("[\u0400-\u052f\u0590-\u0eff\u1100-\u11ff\u3040-\u312f\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff"
                      "\U00020000-\U0003ffff]")
_DECLARATION = re.compile(r"^\s*<[?]xml[^>]*[?]>")
_AGENT = re.compile(r"[A-Za-z0-9_.:-]{1,64}")
_JOB = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}")
# no file on Windows can have these names; index is the list that take writes beside the answers
_DEVICE = re.compile(r"(?i)(con|prn|aux|nul|com\d|lpt\d)(\..*)?|index")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS rounds (round INTEGER PRIMARY KEY, main TEXT, worker TEXT, title TEXT, answer TEXT,
    fields TEXT, blind INTEGER, lease REAL, state TEXT DEFAULT 'open', made REAL, active REAL, expired REAL,
    keep REAL DEFAULT 0, rules TEXT DEFAULT '', note TEXT DEFAULT '', notes INTEGER DEFAULT 0, gone REAL, why TEXT DEFAULT '');
CREATE TABLE IF NOT EXISTS jobs (round INTEGER, job TEXT COLLATE NOCASE, place INTEGER, ids TEXT,
    state TEXT DEFAULT 'waiting', code TEXT, until REAL, tries INTEGER DEFAULT 0, why TEXT DEFAULT '', at REAL,
    seconds REAL, model TEXT, host TEXT, rules TEXT, told REAL, PRIMARY KEY (round, job));
CREATE TABLE IF NOT EXISTS claims (code TEXT PRIMARY KEY, round INTEGER, job TEXT, at REAL, model TEXT, host TEXT,
    rules TEXT, bad INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS seats (agent TEXT PRIMARY KEY, code TEXT, session TEXT, model TEXT, host TEXT, hello REAL,
    heard REAL, gone REAL, why TEXT DEFAULT '');
"""


class Refused(ValueError):
    """What the caller asked for is not done, and what to do instead."""


def _put(path: Path, text: str) -> None:
    part = path.with_name(f".{secrets.token_hex(6)}.part")
    with open(part, "x", encoding="utf-8", newline="\n") as f:  # x: never through a link somebody laid there
        f.write(text)
    os.replace(part, path)


def _remove(folder: Path) -> None:
    def again(remove, name, _error):  # a read-only file, on Windows
        if not os.path.islink(name):
            os.chmod(name, stat.S_IWRITE | stat.S_IREAD)
            remove(name)

    try:
        shutil.rmtree(folder, **{"onexc" if sys.version_info >= (3, 12) else "onerror": again})
    except OSError:  # open in some program: the next call tries again
        pass


def _renamed(old: Path, new: Path) -> None:
    for turn in range(10):  # a virus scanner looks into a new folder for a moment, and Windows does not rename it then
        try:
            return os.rename(old, new)
        except PermissionError:
            if turn == 9:
                raise Refused("Some program holds the new files open. Nothing was put down: try again.") from None
            time.sleep(0.1)


def _secret(text: str) -> bool:
    from .engine.holographic.screen import _secret_in

    return _secret_in(text)


def _words(what: str, text, limit: int, need: bool = True) -> str:
    """*text* as another agent, often of another company, may be handed it."""
    if not isinstance(text, str) or len(text) > limit or (need and not text.strip()):
        raise Refused(f"{what} must be {'' if need else 'empty or '}text of at most {limit} characters.")
    if _secret(text):
        raise Refused(f"{what} looks like it holds a key, a token or a password. Nothing was put down. Take it out: "
                      "the text goes to another agent and its model.")
    return text.strip()


def _parsed(text: str) -> ET.Element:
    """*text*, one element or several, inside an element of ours: there a document type, and what it could define, is an error."""
    return ET.fromstring("<x>" + _DECLARATION.sub("", text) + "</x>")


def _not_english(root: ET.Element) -> str:
    """The first words in *root* that are not English, quotes left out; "" for none."""
    rest = [root]
    while rest:
        one = rest.pop()
        for text in ([] if one.tag == "quote" else [one.text, *one.attrib.values()]) + [child.tail for child in one if one.tag != "quote"]:
            found = _FOREIGN.search(text or "")
            if found:
                return text[max(0, found.start() - 10):found.start() + 20].strip()
        rest += [] if one.tag == "quote" else list(one)
    return ""


def _english(what: str, text: str) -> ET.Element:
    """*text* as agents write to each other, or a refusal that says how."""
    try:
        root = _parsed(text)
    except ET.ParseError as exc:
        raise Refused(f"{what} must be well-formed XML ({exc}). Write &lt; for < and &amp; for & in its text.") from None
    foreign = _not_english(root)
    if foreign:
        raise Refused(f"{what} must be in English: \"{foreign}\". What has to stay in another language goes into a quote element.")
    return root


def _why(text) -> str:
    """A reason in few words. An error's own text may be long or quote a key: cut, or left out, never refused."""
    text = " ".join(str(text or "").split())
    return "(left out: it looked like it held a credential)" if _secret(text) else text[:MAX_WHY]


def when(at: float | None) -> str | None:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(at)) if at else None


def checked(answer: str, fields: list, ids: list, text: str) -> tuple[list[str], str]:
    """What is wrong with the form of an answer, and the answer as it is kept. What it says is the main agent's to judge."""
    if not text.strip():
        return ["The answer is empty."], ""
    if answer == "xml":
        text = "\n".join(line for line in text.strip().split("\n") if not line.startswith("```"))
        try:
            root = _parsed(text)
        except ET.ParseError as exc:
            return [f"The answer is not well-formed XML ({exc}). Write &lt; for < and &amp; for & in its text."], ""
        if len(root) != 1 or root[0].tag != "answer" or (root.text or "").strip() or (root[0].tail or "").strip():
            return ["The answer must be one answer element with everything in it."], ""
        if not "".join(root.itertext()).strip():
            return ["The answer is empty."], ""
        foreign = _not_english(root)
        return ([f"The answer lacks the element {name}." for name in fields if root[0].find(name) is None]
                + ([f"The answer must be in English: \"{foreign}\". A quote in another language goes into a quote element."] if foreign else []),
                text.strip() + "\n")
    # not splitlines(): it also cuts at characters that JSON allows inside a text (U+2028)
    lines = [line for line in text.split("\n") if line.strip() and not line.lstrip().startswith("```")]
    rows, bad = [], []
    for number, line in enumerate(lines if answer == "jsonl" else ["\n".join(lines)], 1):
        try:
            row = json.loads(line)
        except ValueError as exc:
            bad.append(f"Line {number} is not valid JSON ({exc}). A double quote inside a text is written \\\".")
            continue
        if not isinstance(row, dict):
            bad.append(f"Line {number} is not a JSON object.")
            continue
        rows.append(row)
        lacking = [name for name in fields if name not in row]
        if lacking:
            bad.append(f"Line {number} lacks {', '.join(lacking)}.")
    if ids:
        said = [str(row.get("id")) for row in rows]
        for name, found in (("No line for", [i for i in ids if i not in said]),
                            ("More than one line for", sorted({i for i in said if said.count(i) > 1})),
                            ("Not asked for:", sorted({i for i in said if i not in ids}))):
            if found:
                bad.append(f"{name} {', '.join(found[:20])}{' …' if len(found) > 20 else ''}.")
    if not rows and not bad:
        return ["The answer is empty."], ""
    return bad[:30], "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


class Box:
    def __init__(self, data_dir: Path, *, clock=time.time, cleaning: bool = False):
        config = settings.load(Path(data_dir))
        self.data_dir, self.main, self.clock = config.data_dir, config.values["handoff"]["main"].lower(), clock
        self.folder, self.language = config.file(config.values["handoff"]["folder"]), config.values["approvals"]["language"]
        if self.main or cleaning:
            return
        try:
            config.path.open("rb").close()
        except FileNotFoundError:
            pass
        except OSError:  # a sandboxed agent's command: "off" would be the wrong reason
            raise Refused(f"This account may not read {config.path}. Use the handoff tool instead of the command.") from None
        raise Refused("The handoff box is off. It is the user's to turn on, by naming the one agent that may give "
                      "work to others: agents-memory-ledger config --set handoff.main <agent>")

    @contextmanager
    def _open(self):
        """One transaction, after what is overdue was seen to."""
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            if not (self.folder / FILE).exists():
                self._remember()
            db = sqlite3.connect(self.folder / FILE, timeout=15, isolation_level=None)
        except (OSError, sqlite3.OperationalError) as exc:
            raise Refused(f"The box in {self.folder} cannot be opened by this account ({type(exc).__name__}).") from None
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA secure_delete = ON")  # a deleted round's words do not stay in the file's free pages
            db.executescript(_SCHEMA)
            now = self.clock()
            with self._transaction(db):  # its own: what it deleted stays deleted when the call itself is refused
                self._tidy(db, now)
            with self._transaction(db):
                yield db, now
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc) or "busy" in str(exc):
                raise Refused("The box is busy. Nothing was changed: do the same again.") from None
            if "readonly" in str(exc) or "unable to open" in str(exc):
                raise Refused(f"This account may not write in {self.folder}. Use the handoff tool instead of the command, "
                              "or the user sets handoff.folder to a folder that this agent may write in.") from None
            raise
        finally:
            db.close()

    def _remember(self) -> None:
        try:
            known = folders(self.data_dir)
            if str(self.folder) not in known:
                _put(self.data_dir / FOLDERS, json.dumps([*known, str(self.folder)], ensure_ascii=False))
        except OSError:  # an account that may not write there: the folder in use is cleaned all the same
            pass

    def _place(self, number: int, name: str = "") -> Path:
        """A round's folder, or one in it. Not where a link was laid in its place: this process may be allowed more than
        the agent that laid it."""
        place = self.folder / f"{ROUND}{number}" / name
        if place.resolve() != self.folder.resolve() / f"{ROUND}{number}" / name:
            raise Refused(f"{place} is a link to somewhere else. Nothing was read or written.")
        return place

    @staticmethod
    @contextmanager
    def _transaction(db):
        db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            db.execute("ROLLBACK")
            raise
        db.execute("COMMIT")

    # -- expiry and deletion ----------------------------------------------------------------------------------

    def _tidy(self, db, now: float) -> None:
        db.execute("""UPDATE jobs SET code = NULL, why = 'no answer in time', state = CASE
                          WHEN (SELECT state FROM rounds r WHERE r.round = jobs.round) != 'open' THEN 'withdrawn'
                          WHEN tries >= ? THEN 'stuck' ELSE 'waiting' END
                      WHERE state = 'out' AND until <= ?""", (TRIES, now))
        for row in db.execute("SELECT * FROM rounds WHERE state != 'deleted'").fetchall():
            if not (self.folder / f"{ROUND}{row['round']}").is_dir():
                self._delete(db, row["round"], "Its folder was removed by hand.", now)
                continue
            what, at, why = self._due(db, row)
            if what == "paused" and now >= at:
                db.execute("UPDATE rounds SET expired = ? WHERE round = ?", (now, row["round"]))
            elif what == "deleted" and now >= at:
                self._delete(db, row["round"], why, now)
        db.execute("DELETE FROM rounds WHERE state = 'deleted' AND gone < ?", (now - REMEMBERED,))
        db.execute("DELETE FROM seats WHERE heard < ?", (now - REMEMBERED,))
        for left in self.folder.glob(f"{GONE}*"):  # a file of it was open in some program the last time
            _remove(left)
        for left in self.folder.glob(f"{NEW}*"):  # whoever wrote it was ended in the middle
            begun = left.name.removeprefix(NEW).split("-")[0]
            if begun.isdecimal() and now - int(begun) > 3600:
                _remove(left)

    @staticmethod
    def _due(db, row) -> tuple[str, float | None, str]:
        """What happens to a round if nobody does anything, and when. An unfinished one is paused first, and its days
        until deletion count from when that was seen: a machine that was off for a month deletes nothing on waking."""
        n = db.execute("""SELECT COALESCE(SUM(state = 'out'), 0) AS out, COALESCE(SUM(state = 'waiting'), 0) AS waiting,
                                 COALESCE(SUM(state IN ('done', 'stuck') AND told IS NULL), 0) AS untold
                          FROM jobs WHERE round = ?""", (row["round"],)).fetchone()
        if n["out"]:
            return "", None, ""
        if not n["waiting"] and not n["untold"]:
            return "deleted", max(row["active"] + FINISHED, row["keep"]), "It was finished and its answers were taken."
        if row["expired"] is None:
            return "paused", max(row["active"] + SILENT, row["keep"]), ""
        return "deleted", max(row["expired"], row["active"]) + GRACE, (
            f"Nobody touched it for {(SILENT + GRACE) // DAY} days: {n['waiting']} pieces were not done, "
            f"{n['untold']} answers not taken.")

    def _delete(self, db, number: int, why: str, now: float) -> bool:
        """Its files go first, in one step: where a program holds one open nothing is lost, and the next call tries again."""
        place = self.folder / f"{ROUND}{number}"
        away = self.folder / f"{GONE}{number}-{secrets.token_hex(3)}"
        try:
            if place.exists():
                os.rename(place, away)
        except OSError:
            return False
        db.execute("UPDATE rounds SET state = 'deleted', gone = ?, why = ?, note = '' WHERE round = ?", (now, why, number))
        db.execute("DELETE FROM jobs WHERE round = ?", (number,))
        db.execute("DELETE FROM claims WHERE round = ?", (number,))
        if away.exists():
            _remove(away)
        return True

    # -- who may do what --------------------------------------------------------------------------------------

    def _is_main(self, agent: str) -> None:
        if agent != self.main:
            raise Refused(f"Only the user's main agent ({self.main}) gives work to others. You answer what was given to you.")

    def _round(self, db, number, agent: str) -> sqlite3.Row:
        if type(number) is not int:
            raise Refused("round is a round's number.")
        row = db.execute("SELECT * FROM rounds WHERE round = ?", (number,)).fetchone()
        # the main agent of today sees what the one before it gave: else nobody could take those answers
        if row is None or agent not in (self.main, row["worker"]):
            raise Refused(f"There is no round {number} of yours. status lists them.")
        if row["state"] == "deleted":
            raise Refused(f"Round {number} was deleted on {when(row['gone'])}. {row['why']}")
        return row

    @staticmethod
    def _claim(db, job, code) -> sqlite3.Row:
        row = db.execute("SELECT * FROM claims WHERE code = ?", (str(code or ""),)).fetchone()
        if row is None or str(job).casefold() != f"{row['round']}/{row['job']}".casefold():
            raise Refused("No piece of work has that name and code. Both are in the order it was handed out with; "
                          "a round that was deleted has none.")
        return row

    @staticmethod
    def _touch(db, number: int, now: float, worker: str = "") -> None:
        db.execute("UPDATE rounds SET active = ? WHERE round = ?", (now, number))
        if worker:
            db.execute("UPDATE seats SET heard = ? WHERE agent = ?", (now, worker))

    @staticmethod
    def _out(db, agent: str) -> int:
        return db.execute("SELECT COUNT(*) FROM jobs JOIN rounds USING (round) WHERE worker = ? AND jobs.state = 'out'",
                          (agent,)).fetchone()[0]

    @staticmethod
    def _names_out(db, agent: str) -> list[str]:
        return [f"{row['round']}/{row['job']}" for row in db.execute(
            "SELECT jobs.round, job FROM jobs JOIN rounds USING (round) WHERE worker = ? AND jobs.state = 'out' ORDER BY jobs.round, place",
            (agent,))]

    def _present(self, db, seat, now: float) -> bool:
        """Heard lately, or its sub-agents have time left: some tools let a window do nothing while those run."""
        return not seat["gone"] and (now - seat["heard"] < ON_DUTY or self._out(db, seat["agent"]) > 0)

    def _window(self, db, agent: str, now: float) -> dict:
        seat = db.execute("SELECT * FROM seats WHERE agent = ?", (agent,)).fetchone()
        if seat is None:
            return {"agent": agent, "window": "never checked in"}
        state = "left" if seat["gone"] else "on duty" if self._present(db, seat, now) else "silent"
        return {"agent": agent, "window": state, "model": seat["model"], "host": seat["host"],
                "heard_minutes_ago": round((now - seat["heard"]) / MINUTE), **({"why": seat["why"]} if seat["why"] else {})}

    # -- the main agent ---------------------------------------------------------------------------------------

    def post(self, agent: str, *, to: str = "", title: str = "", rules: str | None = None, jobs=(), answer: str = "xml",
             fields=(), blind: bool = True, minutes: int = LEASE, round: int | None = None) -> dict:
        """Put pieces of work down: a new round for agent *to*, or more pieces, or new rules, for *round*."""
        self._is_main(agent)
        pieces = self._pieces(jobs)
        rules = self._rules(rules) if rules else ""
        if round is None:
            to = to.lower() if isinstance(to, str) else ""
            if not _AGENT.fullmatch(to) or to == self.main:
                raise Refused("to names the agent that does the work, by the name it has in Ledger, and not yourself.")
            title = _words("title", title, MAX_TITLE)
            if answer not in ANSWERS:
                raise Refused(f"answer is one of {', '.join(ANSWERS)}.")
            fields = [str(name) for name in fields]
            if type(minutes) is not int or not 5 <= minutes <= 240:
                raise Refused("minutes, the time one piece may take, is between 5 and 240.")
            if not pieces or not rules:
                raise Refused("A round needs rules, what every sub-agent has to do, and jobs, a list of {name?, text, ids?}: the "
                              "material of each piece.")
        elif not pieces and not rules:
            raise Refused("Nothing to add: give jobs, or new rules.")
        # The files are written before anybody has to wait for this call, in a folder that goes if it ends in the middle.
        # Every version of the rules is a file of its own: a piece that is out keeps the one it went out with.
        file = f"rules-{hashlib.sha256(rules.encode()).hexdigest()[:8]}.xml" if rules else ""
        new = self.folder / f"{NEW}{int(self.clock())}-{secrets.token_hex(4)}"
        try:
            for name in ("todo", "draft", "done"):
                (new / name).mkdir(parents=True)
            if file:
                _put(new / file, rules + "\n")
            for number, (_, text, ids) in enumerate(pieces):
                ids = f"<ids>{escape(' '.join(ids))}</ids>\n" if ids else ""
                text = text.replace("]]>", "]]]]><![CDATA[>")  # word for word, whatever it is: nothing in it is markup of ours
                (new / "todo" / f"{number}.part").write_text(f"<work>\n{ids}<material><![CDATA[\n{text}\n]]></material>\n</work>\n",
                                                             encoding="utf-8", newline="\n")
            with self._open() as (db, now):
                fresh = round is None
                if fresh:
                    there = (p.name.removeprefix(ROUND) for p in self.folder.glob(f"{ROUND}*"))
                    round = 1 + max([db.execute("SELECT COALESCE(MAX(round), 0) FROM rounds").fetchone()[0],
                                     *(int(n) for n in there if n.isdecimal())])
                    db.execute("""INSERT INTO rounds (round, main, worker, title, answer, fields, blind, lease, made, active)
                                  VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", (round, agent, to, title, answer,
                               json.dumps(fields), bool(blind), minutes * MINUTE, now, now))
                row = self._round(db, round, agent)
                if row["state"] != "open":
                    raise Refused(f"Round {round} was stopped: start a new one.")
                had = db.execute("SELECT COUNT(*) FROM jobs WHERE round = ?", (round,)).fetchone()[0]
                if had + len(pieces) > MAX_JOBS:
                    raise Refused(f"A round holds {MAX_JOBS} pieces at most.")
                names = [name or f"{number:03d}" for number, (name, _, _) in enumerate(pieces, had + 1)]
                for number, (name, (_, _, ids)) in enumerate(zip(names, pieces), had + 1):
                    if ids and row["answer"] != "jsonl":
                        raise Refused("ids go with answer jsonl: one line for each of them.")
                    try:
                        db.execute("INSERT INTO jobs (round, job, place, ids) VALUES (?, ?, ?, ?)",
                                   (round, name, number, json.dumps(ids)))
                    except sqlite3.IntegrityError:
                        raise Refused(f"There are two pieces named {name} in round {round}.") from None
                place = new if fresh else self._place(round)
                todo = new / "todo" if fresh else self._place(round, "todo")
                for number, name in enumerate(names):
                    os.replace(new / "todo" / f"{number}.part", todo / f"{name}.xml")
                if file and not fresh and not (place / file).exists():
                    os.replace(new / file, place / file)
                db.execute("UPDATE rounds SET active = ?, expired = NULL, rules = CASE WHEN ? = '' THEN rules ELSE ? END WHERE round = ?",
                           (now, file, file, round))
                if fresh:
                    _renamed(new, self.folder / f"{ROUND}{round}")
                return {"round": round, "added": len(pieces), "folder": str(self.folder / f"{ROUND}{round}"),
                        "worker": self._window(db, row["worker"], now)}
        except OSError as exc:
            raise Refused(f"The files could not be written in {self.folder} ({type(exc).__name__}). Nothing was put down.") from None
        finally:
            if new.exists():
                _remove(new)

    @staticmethod
    def _rules(text) -> str:
        text = _DECLARATION.sub("", _words("rules", text, MAX_RULES)).strip()
        root = _english("rules", text)
        if not "".join(root.itertext()).strip():
            raise Refused("rules is empty.")
        if len(root) == 1 and root[0].tag == "rules" and not (root[0].tail or "").strip():
            return text  # with its own outer element
        if not len(root) or (root.text or "").strip():
            raise Refused("rules is made of elements, such as <task>, <steps>, <example> and <answer>, with no text outside of them.")
        return f"<rules>\n{text}\n</rules>"

    @staticmethod
    def _pieces(jobs) -> list[tuple[str, str, list]]:
        if not isinstance(jobs, (list, tuple)):
            raise Refused("jobs is a list of {name, text, ids?}.")
        out = []
        for number, job in enumerate(jobs, 1):
            if not isinstance(job, dict) or set(job) - {"name", "text", "ids"}:
                raise Refused(f"Piece {number} must be {{name, text, ids?}}.")
            name, ids = job.get("name") or "", job.get("ids") or []
            if name and (not isinstance(name, str) or not _JOB.fullmatch(name) or _DEVICE.fullmatch(name)):
                raise Refused(f"Piece {number}: a name has letters, digits, _ - or ., at most 64 of them, and is not index.")
            if not isinstance(ids, list) or len(ids) > MAX_IDS or len({str(i) for i in ids}) != len(ids):
                raise Refused(f"Piece {number}: ids is a list of at most {MAX_IDS} different ones.")
            out.append((name, _words(f"Piece {name or number}", job.get("text"), MAX_TEXT), [str(i) for i in ids]))
        return out

    def note(self, agent: str, round, text: str) -> dict:
        """One line to the other window, given with its next step. It cannot answer. One that was not read yet is replaced:
        two that contradict each other never both arrive."""
        self._is_main(agent)
        text = _words("text", text, MAX_NOTE)
        _english("text", text)
        with self._open() as (db, now):
            row = self._round(db, round, agent)
            if row["notes"] >= MAX_NOTES:
                raise Refused(f"A round takes {MAX_NOTES} notes. What the work needs belongs in its rules (post with round and rules).")
            db.execute("UPDATE rounds SET note = ?, notes = notes + 1 WHERE round = ?", (text, round))
            self._touch(db, round, now)
            return {"round": round, "left": True, **({"replaced_unread": row["note"]} if row["note"] else {}),
                    "worker": self._window(db, row["worker"], now)}

    def take(self, agent: str, round, *, again: bool = False, out: Path | None = None) -> dict:
        """The answers that came since the last take (*again*: all), copied to *out* where one is named."""
        self._is_main(agent)
        with self._open() as (db, now):
            row = self._round(db, round, agent)
            place, ext = self._place(round, "done"), row["answer"]
            rows = db.execute("""SELECT * FROM jobs WHERE round = ? AND state IN ('done', 'stuck') AND (told IS NULL OR ?)
                                 ORDER BY state, place""", (round, bool(again))).fetchall()
            done, stuck = [r for r in rows if r["state"] == "done"], [r for r in rows if r["state"] == "stuck"]
            more = 0 if out else max(0, len(done) - LISTED)
            done = done if out else done[:LISTED]
            about = [{"job": r["job"], "file": str(place / f"{r['job']}.{ext}"), "minutes": _round1(r["seconds"] / MINUTE),
                      "model": r["model"], "host": r["host"], "rules": r["rules"], "at": when(r["at"])} for r in done]
            found = {"answers": {"copied": len(about), "to": str(out)} if out else about, "more": more,
                     "stuck": [{"job": r["job"], "tries": r["tries"], "why": r["why"]} for r in stuck]}
            if len({a["rules"] for a in about}) > 1:
                found["note"] = "The rules changed on the way: rules tells which answers were made under the same ones."
            if not out:
                if sum(f.stat().st_size for f in (Path(a["file"]) for a in about) if f.is_file()) <= INLINE:
                    for a in about:
                        text, problem = self._read(Path(a["file"]))
                        a.update({"problem": problem} if problem else {"text": text})
                return self._took(db, round, agent, [r["job"] for r in (*done, *stuck)], found, now)
        self._copy(about, Path(out))  # many files take long, and nobody waits for them; marked as taken only once they are there
        with self._open() as (db, now):
            return self._took(db, round, agent, [r["job"] for r in (*done, *stuck)], found, now)

    def _took(self, db, number: int, agent: str, jobs: list, found: dict, now: float) -> dict:
        self._round(db, number, agent)
        db.executemany("UPDATE jobs SET told = ? WHERE round = ? AND job = ?", [(now, number, job) for job in jobs])
        if jobs:
            self._touch(db, number, now)
        return {"round": number, **found, **self._state(db, self._round(db, number, agent), now)}

    def _copy(self, about: list[dict], out: Path) -> None:
        texts = {}
        for a in about:
            name = Path(a["file"]).name
            texts[name], problem = self._read(Path(a["file"]))
            if problem:
                raise Refused(f"{a['job']}: {problem} Nothing was copied or marked as taken.")
            if (out / name).exists() and (out / name).read_text(encoding="utf-8", errors="replace") != texts[name]:
                raise Refused(f"{out / name} is there already and says something else. Nothing was copied or marked as taken.")
        out.mkdir(parents=True, exist_ok=True)
        for name, text in texts.items():
            _put(out / name, text)
        index = out / "index.jsonl"
        had = set(index.read_text(encoding="utf-8").split("\n")) if index.exists() else set()
        lines = [json.dumps({**a, "file": Path(a["file"]).name}, ensure_ascii=False) for a in about]
        with open(index, "a", encoding="utf-8", newline="\n") as f:
            f.writelines(line + "\n" for line in lines if line not in had)

    def stop(self, agent: str, round) -> dict:
        """No more pieces go out. Those that are out may still come back."""
        self._is_main(agent)
        with self._open() as (db, now):
            self._round(db, round, agent)
            gone = db.execute("UPDATE jobs SET state = 'withdrawn' WHERE round = ? AND state = 'waiting'", (round,)).rowcount
            db.execute("UPDATE rounds SET state = 'stopped' WHERE round = ?", (round,))
            self._touch(db, round, now)
            return {"withdrawn": gone, **self._state(db, self._round(db, round, agent), now)}

    def keep(self, agent: str, round, days: int = 7) -> dict:
        """Neither pause nor delete it for so many days; a paused one goes on."""
        self._is_main(agent)
        if type(days) is not int or not 1 <= days <= KEEP_DAYS:
            raise Refused(f"days is between 1 and {KEEP_DAYS}.")
        with self._open() as (db, now):
            self._round(db, round, agent)
            db.execute("UPDATE rounds SET keep = ?, expired = NULL, active = ? WHERE round = ?", (now + days * DAY, now, round))
            return self._state(db, self._round(db, round, agent), now)

    def delete(self, agent: str, round, *, force: bool = False) -> dict:
        """Now, not when it is due. What is unfinished or not taken is only thrown away on the user's word (*force*)."""
        self._is_main(agent)
        with self._open() as (db, now):
            self._round(db, round, agent)
            n = self._counts(db, round)
            if not force and (n["out"] or n["waiting"] or n["not_taken"]):
                raise Refused(f"Round {round} is still in use: {n['out']} pieces out, {n['waiting']} waiting, {n['not_taken']} "
                              "answers not taken. Stop it and take them first. Only the user can throw them away, in a "
                              f"terminal: agents-memory-ledger handoff delete {round} --agent {agent} --force")
            if not self._delete(db, round, "It was deleted on request.", now):
                raise Refused(f"A file of round {round} is open in some program: close it and try again.")
            return {"round": round, "deleted": True}

    # -- the other agent's window -----------------------------------------------------------------------------

    def hello(self, agent: str, *, model: str = "", host: str = "", seat: str = "", session: str = "",
              take_over: bool = False) -> dict:
        """Check in: this window, and no other of its agent, takes the work from now on. The seat code tells it apart: not
        every host says which window a call comes from."""
        if agent == self.main:
            raise Refused("You are the main agent: you give work, the others check in.")
        if not isinstance(agent, str) or not _AGENT.fullmatch(agent):
            raise Refused("agent is the name this agent has in Ledger.")
        with self._open() as (db, now):
            was = db.execute("SELECT * FROM seats WHERE agent = ?", (agent,)).fetchone()
            same = was is not None and (was["code"] == seat or bool(session) and was["session"] == session)
            if was is not None and not same and not take_over and self._present(db, was, now):
                raise Refused(f"Another window of {agent} checked in and was heard {round((now - was['heard']) / MINUTE)} minutes "
                              "ago. One window takes the work. If the user wants this one to, or it is this one and lost "
                              "its seat code, say hello with take_over.")
            code = was["code"] if same else secrets.token_hex(3)
            if same:  # said again to name another model, or after its context was summed up
                model, host = model or was["model"], host or was["host"]
            else:  # it cannot give back what another window sent out; an answer that still comes counts
                db.execute("""UPDATE jobs SET state = 'waiting', code = NULL, why = 'its window was replaced' WHERE state = 'out'
                              AND round IN (SELECT round FROM rounds WHERE worker = ? AND state = 'open')""", (agent,))
            db.execute("INSERT OR REPLACE INTO seats (agent, code, session, model, host, hello, heard) VALUES (?, ?, ?, ?, ?, ?, ?)",
                       (agent, code, session, _why(model)[:80], _why(host)[:80], now, now))
            return {"seat": code, "waiting": self._waiting(db, agent), "notes": self._notes(db, agent)}

    @staticmethod
    def _waiting(db, agent: str) -> int:
        return db.execute("""SELECT COUNT(*) FROM jobs JOIN rounds USING (round) WHERE worker = ? AND rounds.state = 'open'
                             AND expired IS NULL AND jobs.state = 'waiting'""", (agent,)).fetchone()[0]

    @staticmethod
    def _notes(db, agent: str) -> list[dict]:
        rows = db.execute("SELECT round, note FROM rounds WHERE worker = ? AND note != '' AND state != 'deleted'", (agent,)).fetchall()
        db.execute("UPDATE rounds SET note = '' WHERE worker = ?", (agent,))
        return [dict(row) for row in rows]

    def _seated(self, db, agent: str, seat: str) -> sqlite3.Row:
        row = db.execute("SELECT * FROM seats WHERE agent = ?", (agent,)).fetchone()
        if row is None:
            raise Refused("Check in first: hello, with the model your sub-agents run on and the tool you run in.")
        if row["code"] != seat:
            raise Refused(f"That is not the seat code of the window that takes {agent}'s work now. If another window took over, "
                          "stop here. If this one lost its code, say hello again.")
        return row

    def next(self, agent: str, seat: str, most: int = 4) -> dict:
        """Up to *most* pieces for as many new sub-agents, or why there are none."""
        with self._open() as (db, now):
            who = self._seated(db, agent, seat)
            db.execute("UPDATE seats SET heard = ?, gone = NULL, why = '' WHERE agent = ?", (now, agent))
            out = self._out(db, agent)
            most = max(1, most) if type(most) is int else 1
            rows = db.execute("""SELECT jobs.round, job, title, answer, fields, blind, lease, ids, rounds.rules FROM jobs JOIN rounds USING (round)
                                 WHERE worker = ? AND rounds.state = 'open' AND expired IS NULL AND jobs.state = 'waiting'
                                 ORDER BY jobs.round, place LIMIT ?""", (agent, max(0, min(most, AT_ONCE - out)))).fetchall()
            jobs = []
            for row in rows:
                place, code = self._place(row["round"]), secrets.token_hex(4)
                db.execute("INSERT INTO claims (code, round, job, at, model, host, rules) VALUES (?, ?, ?, ?, ?, ?, ?)",
                           (code, row["round"], row["job"], now, who["model"], who["host"],
                            row["rules"].removeprefix("rules-").removesuffix(".xml")))
                db.execute("UPDATE jobs SET state = 'out', code = ?, until = ?, tries = tries + 1 WHERE round = ? AND job = ?",
                           (code, now + row["lease"], row["round"], row["job"]))
                self._touch(db, row["round"], now)
                jobs.append({"job": f"{row['round']}/{row['job']}", "code": code, "rules": str(place / row["rules"]) if row["rules"] else "",
                             "todo": str(place / "todo" / f"{row['job']}.xml"),
                             "draft": str(self._draft(row["round"], row["job"], code, row["answer"])), "answer": row["answer"],
                             "fields": json.loads(row["fields"]), "ids": json.loads(row["ids"]), "blind": bool(row["blind"])})
            newest = db.execute("""SELECT MAX(active) FROM rounds WHERE worker = ? AND state = 'open' AND expired IS NULL""",
                                (agent,)).fetchone()[0]
            ended = db.execute("SELECT 1 FROM rounds WHERE worker = ? AND state != 'open' AND active >= ?", (agent, who["hello"])).fetchone()
            # a window may check in before the first work is there, and work comes in waves: both are waited for
            idle = now - max(newest or 0, who["hello"]) >= REST or (newest is None and ended is not None)
            rest = not jobs and not out and idle
            if rest:  # it will not ask again by itself: whoever gives new work has to know that somebody must call it
                db.execute("UPDATE seats SET gone = ?, why = 'it was told to rest' WHERE agent = ?", (now, agent))
            return {"jobs": jobs, "out": out + len(jobs), "still_out": self._names_out(db, agent), "waiting": self._waiting(db, agent), "notes": self._notes(db, agent),
                    "rest": rest}

    def _draft(self, number: int, job: str, code: str, answer: str) -> Path:
        # the code in the name: a piece that went out twice has two sub-agents writing
        return self._place(number, "draft") / f"{job}.{code}.{answer}"

    def hand_in(self, job: str, code: str, result: str | None = None) -> dict:
        """The answer of one piece, from its draft file or *result*. Its form is looked at here, before it is taken."""
        with self._open() as (db, now):
            claim = self._claim(db, job, code)
            row = db.execute("SELECT * FROM jobs WHERE round = ? AND job = ?", (claim["round"], claim["job"])).fetchone()
            of = db.execute("SELECT * FROM rounds WHERE round = ?", (claim["round"],)).fetchone()
            if row["state"] == "done":
                return {"accepted": True, "job": job, "say": "It was handed in already. Nothing is left to do."}
            text, problem = (result, "") if result is not None else self._read(self._draft(claim["round"], claim["job"], code, of["answer"]))
            bad, clean = ([problem], "") if problem else checked(of["answer"], json.loads(of["fields"]), json.loads(row["ids"]), text)
            if len(clean) > MAX_ANSWER:
                bad = [f"The answer is longer than {MAX_ANSWER} characters."]
            if bad:
                db.execute("UPDATE claims SET bad = bad + 1 WHERE code = ?", (code,))
                return {"accepted": False, "job": job, "problems": bad, "say": "Fix this and hand it in again."
                        if claim["bad"] < 2 else "This was the third time. Give it back: drop, and say what does not work."}
            _put(self._place(claim["round"], "done") / f"{claim['job']}.{of['answer']}", clean)
            db.execute("""UPDATE jobs SET state = 'done', code = NULL, why = '', at = ?, seconds = ?, model = ?, host = ?, rules = ?,
                          told = NULL WHERE round = ? AND job = ?""", (now, now - claim["at"], claim["model"], claim["host"],
                                                                       claim["rules"], claim["round"], claim["job"]))
            self._touch(db, claim["round"], now, of["worker"])
            return {"accepted": True, "job": job, "say": "Handed in."}

    @staticmethod
    def _read(path: Path) -> tuple[str, str]:
        """An answer, and what is wrong with its file. Not through a link: it could name a file the sub-agent may not read."""
        try:
            if path.is_symlink() or path.resolve().parent != path.parent.resolve():
                return "", "The answer file is a link. Write the answer itself."
            if path.stat().st_size > 4 * MAX_ANSWER:
                return "", "The answer file is too large."
            return path.read_text(encoding="utf-8-sig"), ""
        except FileNotFoundError:
            return "", f"There is no answer file at {path.as_posix()}."
        except (OSError, UnicodeDecodeError) as exc:
            return "", f"The answer file cannot be read as UTF-8 text ({type(exc).__name__})."

    def drop(self, job: str, code: str, why: str = "") -> dict:
        """Give a piece back: its sub-agent broke off or cannot do it. It goes out again, a few times."""
        with self._open() as (db, now):
            claim = self._claim(db, job, code)
            of = db.execute("SELECT worker, state FROM rounds WHERE round = ?", (claim["round"],)).fetchone()
            db.execute("""UPDATE jobs SET code = NULL, why = ?, state = CASE WHEN ? != 'open' THEN 'withdrawn'
                              WHEN tries >= ? THEN 'stuck' ELSE 'waiting' END
                          WHERE round = ? AND job = ? AND state = 'out' AND code = ?""",
                       (_why(why), of["state"], TRIES, claim["round"], claim["job"], code))
            self._touch(db, claim["round"], now, of["worker"])
            state = db.execute("SELECT state FROM jobs WHERE round = ? AND job = ?", (claim["round"], claim["job"])).fetchone()[0]
            return {"job": job, "now": state}

    def bye(self, agent: str, seat: str, why: str = "") -> dict:
        """Check out, with the reason: the main agent sees that nobody takes its work, and why."""
        with self._open() as (db, now):
            self._seated(db, agent, seat)
            db.execute("UPDATE seats SET gone = ?, heard = ?, why = ? WHERE agent = ?", (now, now, _why(why), agent))
            return {"left": True, "still_out": self._names_out(db, agent)}

    # -- both -------------------------------------------------------------------------------------------------

    @staticmethod
    def _counts(db, number: int) -> dict:
        row = db.execute("""SELECT COALESCE(SUM(state = 'waiting'), 0) AS waiting, COALESCE(SUM(state = 'out'), 0) AS out,
                                   COALESCE(SUM(state = 'done'), 0) AS done, COALESCE(SUM(state = 'stuck'), 0) AS stuck,
                                   COALESCE(SUM(state = 'withdrawn'), 0) AS withdrawn,
                                   COALESCE(SUM(state IN ('done', 'stuck') AND told IS NULL), 0) AS not_taken
                            FROM jobs WHERE round = ?""", (number,)).fetchone()
        return dict(row)

    def _state(self, db, row, now: float) -> dict:
        number, n = row["round"], self._counts(db, row["round"])
        took = sorted(r[0] for r in db.execute("SELECT seconds FROM jobs WHERE round = ? AND state = 'done'", (number,)))
        left, typical = n["waiting"] + n["out"], took[len(took) // 2] / MINUTE if took else 0
        what, at, _ = self._due(db, row)
        state = "paused: nobody touched it for a week. keep makes it go on" if row["expired"] else row["state"]
        given_back = db.execute("""SELECT job, tries, why FROM jobs WHERE round = ? AND state IN ('waiting', 'stuck') AND why != ''
                                   ORDER BY place LIMIT 5""", (number,)).fetchall()
        return {"round": number, "title": row["title"], "state": state, "pieces": n, "worker": self._window(db, row["worker"], now),
                **({"minutes_a_piece": _round1(typical)} if took else {}),
                # a guess from this round's own pace, not from anybody's word
                **({"minutes_left": max(1, round(typical * left / min(left, AT_ONCE)))} if left and len(took) >= 3 else {}),
                **({"given_back": [dict(r) for r in given_back]} if given_back else {}),
                **({"if_nobody_does_anything": f"{what} on {when(at)}"} if what else {})}

    def status(self, agent: str, round: int | None = None) -> dict:
        """How the rounds this agent gave, or was given, are doing."""
        with self._open() as (db, now):
            if round is not None:
                return self._state(db, self._round(db, round, agent), now)
            rows = db.execute("SELECT * FROM rounds WHERE ? IN (?, worker) AND state != 'deleted' ORDER BY round",
                              (agent, self.main)).fetchall()
            return {"rounds": [self._state(db, row, now) for row in rows]}


def _round1(value: float) -> float:
    return round(value, 1)


def folders(data_dir: Path) -> list[str]:
    """Where the box of this data directory is or has been."""
    try:
        known = json.loads((Path(data_dir) / FOLDERS).read_text(encoding="utf-8"))
        return [one for one in known if isinstance(one, str)] if isinstance(known, list) else []
    except (OSError, ValueError):
        return []


def sweep(data_dir: Path, *, clock=time.time) -> None:
    """Expire and delete what is overdue although nobody uses the box any more, it was turned off, or the user gave it another
    folder since. The service calls it."""
    now = Box(data_dir, clock=clock, cleaning=True).folder
    for folder in {str(now), *folders(data_dir)}:
        box = Box(data_dir, clock=clock, cleaning=True)
        box.folder = Path(folder)
        if not (box.folder / FILE).is_file():
            continue
        with box._open() as (db, _):
            left = db.execute("SELECT COUNT(*) FROM rounds").fetchone()[0]
        if not left and box.folder != now:  # nothing of the box is there any more
            (box.folder / FILE).unlink(missing_ok=True)
            _put(Path(data_dir) / FOLDERS, json.dumps([one for one in folders(data_dir) if one != folder], ensure_ascii=False))
            try:
                box.folder.rmdir()  # only an empty one
            except OSError:
                pass
