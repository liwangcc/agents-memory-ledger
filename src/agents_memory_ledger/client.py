"""How a client finds, starts and calls the service of a data directory. The command line uses it now; the
agent adapters will. A client only ever names the data directory: the port and token come from service.json.

A host may start a process with this for every message and every tool call, and the person waits for it: what only
starting or stopping the service needs is loaded there (training/runs/hook-start-20261224)."""
from __future__ import annotations

import json
import os
import re
import socket
import sys
import threading
import time
from pathlib import Path

ADDRESS = "service.json"  # lifecycle.ADDRESS, which would load the log, the settings and sqlite with it


class Unavailable(RuntimeError):
    """No service answers for the data directory, and none could be started."""


def call(service: dict, method: str, path: str, body: dict | None = None, *, agent: str = "cli",
         instance: str = "", timeout: float = 30.0) -> tuple[int, dict]:
    """One request to a published service: (HTTP status, JSON body). Raises OSError when nothing answers, Unavailable
    when the answer breaks off: the service has done what was asked then, and a write is not to be sent again.
    Said over a socket, so never through a proxy: urllib.request takes longer to load than the service to answer."""
    where = re.fullmatch(r"http://(.+):([0-9]+)", service["url"])
    if not where:
        raise ValueError("not the address of a service")
    host, port = where.groups()
    data = b"" if body is None else json.dumps(body).encode("utf-8")
    lines = [f"{method} {path} HTTP/1.1", f"Host: {host}:{port}", "Connection: close", f"Content-Length: {len(data)}",
             "Content-Type: application/json", f"Authorization: Bearer {service['token']}", f"X-Agent-Id: {agent}",
             *([f"X-Agent-Instance: {instance}"] if instance else [])]
    if re.search(r"[\r\n]", "".join(lines)):
        raise ValueError("a line break in what names a request")
    with socket.create_connection((host.strip("[]"), int(port)), timeout) as line, line.makefile("rb") as answer:
        line.sendall("\r\n".join([*lines, "", ""]).encode("latin-1") + data)
        status, length = answer.readline().split(), 0
        if len(status) < 2:
            raise ConnectionResetError("the service closed the connection without an answer")
        try:
            while (header := answer.readline()).strip():
                name, _, value = header.partition(b":")
                if name.lower() == b"content-length":
                    length = int(value)
            said = answer.read(length)
        except OSError:
            header = said = b""
        if not header or len(said) < length:  # the headers end with an empty line, not with nothing
            raise Unavailable("The memory service stopped in the middle of its answer.")
        return int(status[1]), json.loads(said)


TOOL_WAIT = 5.0  # seconds a tool's result waits for the service at most: a host's hook after a tool (within)
_ACT = 1200  # characters of what a tool was given
# A command, or a tool given a path or a word, that only looks: of 170 such calls none brought a fact (training/runs/act-20261224).
# These are not compiled for the hook of every message, which has no use for them
_LOOKS = (r"(?i)(?:ls|dir|cat|type|head|tail|less|more|wc|pwd|cd|echo|which|where|file|stat|tree|find|fd|rg|grep|egrep|findstr|diff"
          r"|sort|uniq|cut|jq|true|sed\s+-n|git(?:\s+(?:-C\s+\S+|--no-pager))*\s+(?:status|log|diff|show|blame|ls-files|grep|rev-parse)"
          r"|get-childitem|get-content|select-string|select-object)(?![\w.=:-])")
# but for one that writes a file, or runs something else
_WRITES = (r"(?i)(?<!(?<![^\s;|&(])[02-9])[1&]?>{1,2}\|?\s*(?!&\d|&-|/dev/null\b|nul\b|\s)[^\s>]|\s-(?:delete|exec\w*|ok\w*|fprintf?|fls|x)\b|--(?:exec|output)\b"
           r"|[$<>]\(|`|\bsort\b[^|;&\n]*\s-o|\b(?:sed|jq)\b[^|;&\n]*\s-i")
# a comment first: the apostrophe of "# Let's commit" opens no quotation; and "D:\\my shop\\" is closed, though a quote follows a "\\"
_QUOTED = r"(?<![^\s;|&(])#[^\n]*|'[^']*'|\"(?:\\(?!\"\s*(?:[;|&\n]|$))[\s\S]|[^\"\\])*\\?\""
_BETWEEN, _BARE = r"&&|\|\||(?<![>&])&(?![>&])|[;|\n]", r"[!-~]*"
_OURS = r"agents_memory_ledger|^(?:fact_(?:store|feedback|experience)|recall|memory_status)$"
_CHANGES = re.compile(r"edit|write|patch|create", re.I)  # in the name of a host's tool that changes files
_FILE_KEYS = {"path", "file", "filepath", "filename", "notebookpath", "targetfile"}  # its argument that names the file
_PATCHED = re.compile(r"^\*\*\* (?:Update|Add|Delete) File: (.+)$", re.M)  # the files a patch text names


def wrote(tool, args, cwd: str = "") -> list[str]:
    """The files a host's own tool call wrote, absolute, for /v1/updates to find a fact's document among: what a
    tool whose name says it changes files (Edit, Write, write_file, patch, apply_patch) names as its file, and the
    files a patch text names. [] for any other tool. Nothing of what was written is taken.
    shortcut: a file a shell command changed is not seen; read the command if that is how documents get changed."""
    if not isinstance(tool, str) or not isinstance(args, dict) or not _CHANGES.search(tool):
        return []
    named = [value for key, value in args.items() if isinstance(value, str) and "\n" not in value
             and str(key).replace("_", "").lower() in _FILE_KEYS]
    named += [path for value in args.values() if isinstance(value, str) for path in _PATCHED.findall(value)]
    return [os.path.abspath(os.path.join(cwd, path.strip())) for path in named if 0 < len(path.strip()) <= 1024][:16]


def doing(tool, args) -> str:
    """What a host's tool call was given, in one text with the tool's name, for /v1/updates to look up what bears on it: the
    beginning of the values, for their names say nothing of the work, and what an edit takes out last. "" for a call that
    only looks around, for this memory's own tools and for nothing."""
    if not isinstance(tool, str) or re.search(_OURS, tool):
        return ""
    command = (args.get("command") or args.get("cmd")) if isinstance(args, dict) else None
    if command and _looks(command):
        return ""
    says, texts, taken, room = bool(command or _CHANGES.search(tool)), [], [], _ACT
    waiting, seen = [(args, "", False)], 0  # a value, the name it goes by, whether an edit takes it out
    while waiting and room > 0 and seen < 1000:
        (x, name, out), seen = waiting.pop(), seen + 1
        if isinstance(x, dict):
            waiting += [(v, str(k).replace("_", "").lower(), out or str(k).lower().startswith("old")) for k, v in list(x.items())[:200]][::-1]
        elif isinstance(x, (list, tuple)):
            waiting += [(v, name, out) for v in x[:200]][::-1]
        elif isinstance(x, str) and (x := (re.sub(r"(?m)^-.*\n?", "", x[:20_000]) if "*** Begin Patch" in x[:200] else x).strip()[:_ACT]):
            says = says or name not in _FILE_KEYS and not re.fullmatch(_BARE, x)
            (taken if out else texts).append(x)
            room -= 0 if out else len(x) + 1
    said = "\n".join([*texts, *taken])
    return f"{tool}: {said}"[:_ACT] if said and says else ""


def _looks(command) -> bool:
    """Whether a shell command only looks around: each part of it, and none writes a file."""
    if isinstance(command, (list, tuple)):  # ["bash", "-lc", "git status"]
        command = " ".join(map(str, command[2:] if len(command) > 2 and str(command[1]).startswith("-") else command))
    quoted = lambda found: "" if found[0].startswith("#") else "''"
    plain = re.sub(_QUOTED, quoted, command[:4000]) if isinstance(command, str) else ""
    parts = [part.strip(" \t(){}") for part in re.split(_BETWEEN, plain)]
    return any(parts) and not re.search(_WRITES, plain) and all(re.match(_LOOKS, part) for part in parts if part)


def find(data_dir: Path) -> dict | None:
    """The service published for *data_dir* and answering now, with its token, whether it wants to hear what the agent does
    ("acts": doing) and can be asked later what came of it ("later"), and whether the user lets Antigravity's hook read the
    reply before a message in the conversation's record ("transcript"); None when there is none."""
    try:
        service = json.loads((Path(data_dir) / ADDRESS).read_text(encoding="utf-8"))
        service["token"] = Path(service["token_file"]).read_text(encoding="ascii")
        status, health = call(service, "GET", "/v1/health", timeout=2.0)
    except (OSError, ValueError, KeyError, Unavailable):
        return None  # not published, half written, or left behind by a process that died
    wants = {name: health.get(name) is True for name in ("acts", "later", "transcript")}
    return {**service, **wants} if status == 200 and not health.get("stopping") else None


_VIA_WMI = (
    "$vars = [string[]](Get-ChildItem Env: | ForEach-Object { $_.Name + '=' + $_.Value }); "
    "$start = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly "
    "-Property @{ ShowWindow = [uint16]0; EnvironmentVariables = $vars }; "
    "$made = Invoke-CimMethod -ClassName Win32_Process -MethodName Create "
    "-Arguments @{ CommandLine = $env:AGENTS_MEMORY_LEDGER_START; ProcessStartupInformation = $start }; "
    "exit $made.ReturnValue")


def _in_a_job(process) -> bool:
    import ctypes

    held = ctypes.c_int(0)
    answered = ctypes.windll.kernel32.IsProcessInJob(ctypes.c_void_p(int(process._handle)), None, ctypes.byref(held))
    return bool(answered and held.value)


def _start(command: list[str], environ: dict):
    """The process of a service started so that it outlives this client. On Windows a host may hold its children in a job
    object that kills them all when the host exits (an MCP client does that to its servers, and a virtual
    environment's python.exe to the interpreter it starts). The service is started leaving the jobs that allow
    it; when it is still in one, it is started through WMI instead, which creates the process outside them.
    None when it was started through WMI: there is no process to watch then."""
    import subprocess

    quiet = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL,
             "close_fds": True, "env": environ}
    if os.name != "nt":
        return subprocess.Popen(command, start_new_session=True, **quiet)
    flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    try:
        process = subprocess.Popen(command, creationflags=flags | subprocess.CREATE_BREAKAWAY_FROM_JOB, **quiet)
    except OSError:  # the innermost job does not let its processes leave
        process = None
    if process is not None:
        if not _in_a_job(process):
            return process
        process.kill()  # milliseconds old: it has not opened anything yet
        process.wait()
    shell = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    try:
        subprocess.run([str(shell), "-NoProfile", "-NonInteractive", "-Command", _VIA_WMI], check=True, timeout=60,
                       capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW,
                       env={**environ, "AGENTS_MEMORY_LEDGER_START": subprocess.list2cmdline(command)})
        return None
    except (OSError, subprocess.SubprocessError):
        # shortcut: inside the job after all; the service then ends with this host and the next client restarts it
        return subprocess.Popen(command, creationflags=flags, **quiet)


def ensure(data_dir: Path, *, wait: float = 30.0, command: list[str] | None = None) -> dict:
    """The running service of *data_dir*, started first when lifecycle.start_on_client_connect allows it.
    Several clients may do this at once: the instance lock leaves one service, and all of them find it.
    *command* is how to run agents-memory-ledger from a client in another Python (an adapter inside its agent)."""
    data_dir = Path(data_dir)
    service = find(data_dir)
    if service:
        return service
    from . import config as settings
    from . import lifecycle

    if not settings.load(data_dir).values["lifecycle"]["start_on_client_connect"]:
        raise Unavailable("The memory service is not running (lifecycle.start_on_client_connect is off).")
    environ = dict(os.environ)
    if command:  # the agent's own Python settings must not reach the service's interpreter
        for name in ("PYTHONPATH", "PYTHONHOME"):
            environ.pop(name, None)
    process = _start([*(command or [sys.executable, "-m", "agents_memory_ledger"]), "service", "run",
                      "--data-dir", str(data_dir)], environ)
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        service = find(data_dir)
        if service:
            return service
        if (process is not None and process.poll() not in (None, lifecycle.ALREADY_RUNNING)
                and not lifecycle.running(data_dir)):
            raise Unavailable(f"The memory service did not start (exit code {process.returncode}): "
                              "run `agents-memory-ledger service run` to see why.")
        time.sleep(0.1)
    raise Unavailable(f"The memory service did not answer within {wait:.0f} seconds.")


def stop(data_dir: Path, *, wait: float = 30.0) -> bool:
    """Ask the service of *data_dir* to stop and wait until it has. False when none was running."""
    service = find(Path(data_dir))
    if not service:
        return False
    from . import lifecycle

    call(service, "POST", "/v1/service/stop", {})
    deadline = time.monotonic() + wait
    while lifecycle.running(Path(data_dir)):
        if time.monotonic() > deadline:
            raise Unavailable(f"The memory service did not stop within {wait:.0f} seconds.")
        time.sleep(0.1)
    return True


class Session:
    """An agent's standing connection: finds or starts the service, registers the agent so the service stays up
    while it runs, and registers again when the service was restarted."""

    def __init__(self, data_dir: Path, agent: str, *, version: str = "", capabilities: tuple = (),
                 command: list[str] | None = None, wait: float = 30.0):
        self.data_dir, self.agent, self.command, self.wait = Path(data_dir), agent, command, wait
        self.instance = f"{agent}-{os.urandom(16).hex()}"
        self._hello = {"capabilities": list(capabilities)}
        self._version, self._service, self._closed = version, None, threading.Event()
        self._lock = threading.Lock()

    def _register(self, service: dict) -> dict:
        status, answer = call(service, "POST", "/v1/sessions/connect", self._hello, agent=self.agent,
                              instance=self.instance)
        if status != 200:
            raise Unavailable(f"The memory service refused the connection ({answer.get('code')}).")
        self._service = service
        return answer

    def _connect(self) -> None:
        answer = self._register(ensure(self.data_dir, command=self.command, wait=self.wait))
        if not getattr(self, "_beating", False):
            self._beating = True
            threading.Thread(target=self._beat, args=(answer["heartbeat_seconds"],), daemon=True).start()

    def _beat(self, seconds: float) -> None:
        while not self._closed.wait(seconds):
            service = self._service
            if service is None:
                self._rejoin()
                continue
            try:
                status, _ = call(service, "POST", "/v1/sessions/heartbeat", {}, agent=self.agent,
                                 instance=self.instance, timeout=5.0)
                if status not in (401, 404):
                    continue
            except (OSError, ValueError, Unavailable):
                pass
            with self._lock:
                if self._service is service:
                    self._service = None

    def _rejoin(self) -> None:
        """Register with a service that someone else started since (a hook, another agent), so that it stays up while
        this agent runs. Never start one here: `service stop` would not last."""
        found = find(self.data_dir)
        with self._lock:
            if found and self._service is None:
                try:
                    self._register(found)
                except (Unavailable, OSError, ValueError):
                    pass  # gone again: the next beat looks again

    def request(self, method: str, path: str, body: dict | None = None, *, timeout: float = 30.0, once: bool = False) -> tuple[int, dict]:
        """(HTTP status, JSON body), reconnecting once when the service went away. *once*: but not where it did not answer in
        time, for someone waits. Raises Unavailable or OSError."""
        with self._lock:
            for attempt in (1, 2):
                if self._service is None:
                    self._connect()
                try:
                    status, answer = call(self._service, method, path, body, agent=self.agent,
                                          instance=self.instance, timeout=timeout)
                except (OSError, ValueError) as exc:
                    status, answer = 0, {}
                    if once and isinstance(exc, TimeoutError):
                        break
                if attempt == 2 or (status not in (0, 401) and answer.get("code") != "stopping"):
                    break
                self._service = None  # gone, restarted with a new token, or stopping: find or start it again
            if status == 0:
                raise Unavailable("The memory service does not answer.")
            return status, answer

    def close(self) -> None:
        self._closed.set()
        if self._service:
            try:
                call(self._service, "DELETE", f"/v1/sessions/{self.instance}", agent=self.agent, timeout=5.0)
            except (OSError, ValueError, Unavailable):
                pass
