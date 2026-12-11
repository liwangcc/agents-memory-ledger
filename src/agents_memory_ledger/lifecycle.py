"""What makes the service one process per data directory that clients can find: the instance lock, the
published address (service.json) and token, and the log file."""
from __future__ import annotations

import copy
import logging
import os
import re
import secrets
import subprocess
import time
import traceback
from logging.handlers import RotatingFileHandler
from pathlib import Path

from . import __version__
from .host import atomic_json_write

LOCK = "service.lock"
ADDRESS = "service.json"
LOG = Path("logs") / "service.log"
DEFAULT_PORT = 8797
ALREADY_RUNNING = 3  # exit code of `service run` when another instance holds the data directory


class InstanceLock:
    """An exclusive lock on a file, held until release() or the end of the process (the system drops it when
    the process dies, however it dies)."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(path, "a+b")

    def acquire(self) -> bool:
        self._file.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(self._file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        return True

    def release(self) -> None:
        self._file.close()


def running(data_dir: Path) -> bool:
    """Whether a service holds *data_dir* now."""
    if not (Path(data_dir) / LOCK).is_file():
        return False
    lock = InstanceLock(Path(data_dir) / LOCK)
    try:
        return not lock.acquire()
    finally:
        lock.release()


def _windows_tool(name: str, *args: str) -> bytes:
    tool = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / name  # never one found on PATH
    return subprocess.run([str(tool), *args], check=True, capture_output=True,
                          creationflags=subprocess.CREATE_NO_WINDOW).stdout


def user_sid() -> str:
    """The Windows account this process runs as, as a SID."""
    sid = _windows_tool("whoami.exe", "/user", "/fo", "csv", "/nh").strip().rsplit(b",", 1)[-1].strip(b'"')
    if not re.fullmatch(rb"S-1-[0-9-]+", sid):
        raise RuntimeError("whoami did not name this account")
    return sid.decode("ascii")


def write_private(path: Path, text: str) -> None:
    """Write *text* to a new file that only this account, SYSTEM and Administrators can open. On Windows a file
    takes its directory's permissions, and a profile directory may grant other accounts and sandboxes: the
    permissions are replaced before the text is in the file, and a failure to replace them leaves no file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)  # never a file someone else made and owns
    handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        if os.name == "nt":
            try:
                _windows_tool("icacls.exe", str(path), "/inheritance:r", "/grant:r", f"*{user_sid()}:F",
                              "*S-1-5-18:F", "*S-1-5-32-544:F")
            except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
                raise RuntimeError(f"{path.name} could not be restricted to this account ({type(exc).__name__}); "
                                   "the data directory needs a file system with permissions") from None
        os.write(handle, text.encode("ascii"))
    except BaseException:
        os.close(handle)
        path.unlink(missing_ok=True)
        raise
    os.close(handle)


def publish(data_dir: Path, token_file: Path, host: str, port: int) -> str:
    """Write a new token, then the address clients read. Returns the token."""
    token = secrets.token_urlsafe(32)
    write_private(token_file, token)
    name = f"[{host}]" if ":" in host else host
    atomic_json_write(data_dir / ADDRESS, {
        "url": f"http://{name}:{port}", "pid": os.getpid(), "version": __version__,
        "started_at": int(time.time()), "token_file": str(token_file)}, mode=0o600)
    return token


def unpublish(data_dir: Path, token_file: Path) -> None:
    for path in (data_dir / ADDRESS, token_file):
        path.unlink(missing_ok=True)


def failed(exc: BaseException, frames: int = 8) -> str:
    """A failure as the log may say it: its type and where it happened, innermost call first (file:line function),
    never its message, which may quote a fact or a prompt."""
    stack = traceback.extract_tb(exc.__traceback__)[-frames:]
    where = " < ".join(f"{Path(frame.filename).name}:{frame.lineno} {frame.name}" for frame in reversed(stack))
    return f"{type(exc).__name__} at {where}" if where else type(exc).__name__


class DiagnosticFormatter(logging.Formatter):
    """Third-party log messages and exception text can contain complete request bodies."""
    _reviewed = {"agents_memory_ledger.service", "agents_memory_ledger.sidecar", "agents_memory_ledger.mcp",
                 "agents_memory_ledger.engine.semantic", "agents_memory_ledger.engine.semantic.write_gate"}

    def format(self, record):
        record = copy.copy(record)
        if record.name not in self._reviewed:
            record.name = "dependency"
            record.msg = f"{Path(record.pathname).name}:{record.lineno} {record.funcName}"
            record.args = ()
        if record.exc_info and record.exc_info[1]:
            record.msg = record.getMessage() + " (" + failed(record.exc_info[1]) + ")"
            record.args = ()
        record.exc_info = record.exc_text = record.stack_info = None
        return super().format(record)


def log_to_file(data_dir: Path) -> logging.Handler:
    """The service's log: request lines without bodies, and warnings of the engine. No fact text, no prompt,
    no token is formatted into either. Returns the handler to remove when the service ends."""
    path = data_dir / LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(path, maxBytes=1 << 20, backupCount=3, encoding="utf-8")
    handler.setFormatter(DiagnosticFormatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    root = logging.getLogger()
    root.addHandler(handler)
    root.setLevel(logging.WARNING)
    logging.getLogger("agents_memory_ledger").setLevel(logging.INFO)
    return handler
