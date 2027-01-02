"""A host starts the hooks' process before every message and after every tool, and the person waits for it: it loads
no more than asking takes. And the request itself, which client.py says over a socket for that reason."""
import json
import socket
import struct
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from agents_memory_ledger import adapters, client, lifecycle

SRC = Path(__file__).resolve().parents[2] / "src"
SLOW = ("argparse", "http.client", "logging", "sqlite3", "ssl", "subprocess", "tomllib", "urllib.request")


@pytest.mark.parametrize("hook", ["codex_hook", "antigravity"])
def test_a_hook_that_finds_the_service_loads_nothing_slow(hook):
    code = (f"import sys; sys.path.insert(0, {str(SRC)!r}); before = set(sys.modules); "
            f"import agents_memory_ledger.adapters.{hook}; print(*sorted(set({SLOW!r}) & set(sys.modules) - before))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and out.stdout.split() == [], out.stdout + out.stderr


def test_the_address_file_is_the_one_the_service_writes():
    assert client.ADDRESS == lifecycle.ADDRESS


def served(answer: bytes) -> tuple[dict, list]:
    """A service that takes one request and says *answer*: (how it is published, what it was sent)."""
    listener, sent = socket.create_server(("127.0.0.1", 0)), []

    def serve():
        line, _ = listener.accept()
        with listener, line:
            raw = b""
            while b"\r\n\r\n" not in raw:
                raw += line.recv(65536)
            head, _, body = raw.partition(b"\r\n\r\n")
            length = int(head.lower().split(b"content-length:")[1].split()[0])
            while len(body) < length:
                body += line.recv(65536)
            sent.extend([head.decode("latin-1").split("\r\n"), body])
            line.sendall(answer)

    threading.Thread(target=serve, daemon=True).start()
    return {"url": f"http://127.0.0.1:{listener.getsockname()[1]}", "token": "t0"}, sent


def test_a_request_and_its_answer():
    text = json.dumps({"context": "渡船 " * 20000}, ensure_ascii=False).encode("utf-8")
    service, sent = served(b"HTTP/1.0 200 OK\r\nContent-Type: application/json\r\ncontent-length: %d\r\n\r\n%s" % (len(text), text))
    status, body = client.call(service, "POST", "/v1/recall", {"prompt": "渡船"}, agent="zcode", instance="zcode-1")
    assert status == 200 and body == json.loads(text)
    head, asked = sent
    assert head[0] == "POST /v1/recall HTTP/1.1" and json.loads(asked) == {"prompt": "渡船"}
    assert {"Authorization: Bearer t0", "X-Agent-Id: zcode", "X-Agent-Instance: zcode-1"} <= set(head)


def test_a_refusal_is_an_answer_and_silence_is_an_error():
    service, _ = served(b'HTTP/1.0 401 Unauthorized\r\nContent-Length: 23\r\n\r\n{"code":"unauthorized"}')
    assert client.call(service, "GET", "/v1/health") == (401, {"code": "unauthorized"})
    for answer, error in ((b"", OSError), (b"HTTP/1.0 200 OK\r\nContent-Length: 90\r\n\r\n{", client.Unavailable)):
        service, _ = served(answer)
        with pytest.raises(error):  # closed without a word; cut off half-way: both are what every caller expects
            client.call(service, "GET", "/v1/health", timeout=10)


@pytest.mark.parametrize("answer, reset", [
    (b"HTTP/1.0 200 OK\r\nContent-Le", False), (b"HTTP/1.0 200 OK\r\n", False), (b"HTTP/1.0 200 OK\r\nContent-Length: 90\r\n\r\n{", True)])
def test_an_answer_that_breaks_off_anywhere_is_no_answer(answer, reset):
    """In the headers, after them, by a close or by a reset: the service had begun to say that it was done."""
    listener = socket.create_server(("127.0.0.1", 0))

    def serve():
        line, _ = listener.accept()
        with listener, line:
            line.recv(65536)
            line.sendall(answer)
            time.sleep(0.2)
            if reset:
                line.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("hh" if sys.platform == "win32" else "ii", 1, 0))

    threading.Thread(target=serve, daemon=True).start()
    with pytest.raises(client.Unavailable):
        client.call({"url": f"http://127.0.0.1:{listener.getsockname()[1]}", "token": "t"}, "GET", "/v1/health", timeout=10)


def test_a_write_whose_answer_broke_off_is_not_sent_again(tmp_path, monkeypatch):
    """The service did it before it stopped: a second fact_feedback would count twice."""
    calls = []

    def call(service, method, path, body=None, **more):
        calls.append(path)
        if path == "/v1/sessions/connect":
            return 200, {"heartbeat_seconds": 3600}
        raise client.Unavailable("synthetic")

    monkeypatch.setattr(client, "call", call)
    monkeypatch.setattr(client, "ensure", lambda *a, **k: {"url": "http://127.0.0.1:9", "token": "t"})
    session = client.Session(tmp_path, "codex")
    with pytest.raises(client.Unavailable):
        session.request("POST", "/v1/tools/fact_feedback", {"fact_id": 1})
    assert calls == ["/v1/sessions/connect", "/v1/tools/fact_feedback"]
    session.close()  # nor does a broken answer fail the goodbye


def test_a_request_that_someone_waits_for_is_not_sent_again_where_time_ran_out(tmp_path, monkeypatch):
    """A tool's result in Hermes, before a service that hangs. One that was started again since is found as ever."""
    sent, fails = [], []

    def call(service, method, path, body=None, **more):
        if path == "/v1/sessions/connect":
            return 200, {"heartbeat_seconds": 3600}
        sent.append(path)
        if fails:
            raise fails.pop(0)
        return 200, {"notice": "x"}

    monkeypatch.setattr(client, "call", call)
    monkeypatch.setattr(client, "ensure", lambda *a, **k: {"url": "http://127.0.0.1:9", "token": "t"})
    session = client.Session(tmp_path, "hermes")
    for error, once, times, answered in ((TimeoutError, True, 1, False), (TimeoutError, False, 2, True), (ConnectionRefusedError, True, 2, True), (None, True, 1, True)):
        sent.clear(), fails.extend([error("synthetic")] if error else [])
        if answered:
            assert session.request("POST", "/v1/updates", {}, once=once) == (200, {"notice": "x"})
        else:
            with pytest.raises(client.Unavailable):
                session.request("POST", "/v1/updates", {}, once=once)
        assert len(sent) == times, error
    session.close()


def test_a_whole_recall_loads_nothing_slow_either(tmp_path):
    """The hook as a host runs it, against a service that answers: what it prints, and what it had loaded by then."""
    asked = []

    class Service(BaseHTTPRequestHandler):
        def reply(self):
            asked.append((self.path, self.rfile.read(int(self.headers.get("Content-Length") or 0))))
            data = json.dumps({"context": "渡船七点开", "ok": True}, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = reply

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Service) as service:
        threading.Thread(target=service.serve_forever, daemon=True).start()
        (tmp_path / "token").write_text("t0", encoding="ascii")
        (tmp_path / client.ADDRESS).write_text(json.dumps({"url": f"http://127.0.0.1:{service.server_port}",
                                                           "token_file": str(tmp_path / "token")}), encoding="utf-8")
        code = (f"import sys; sys.path.insert(0, {str(SRC)!r}); before = set(sys.modules); "
                f"sys.argv = ['hook', '--agent', 'zcode', '--data-dir', {str(tmp_path)!r}]; "
                "from agents_memory_ledger.adapters import codex_hook; codex_hook.main(); "
                f"print(*sorted(set({SLOW!r}) & set(sys.modules) - before), file=sys.stderr)")
        event = {"hook_event_name": "UserPromptSubmit", "prompt": "渡船几点开？", "session_id": "s"}
        out = subprocess.run([sys.executable, "-c", code], input=json.dumps(event).encode(), capture_output=True, timeout=60)
        service.shutdown()
    assert json.loads(out.stdout)["hookSpecificOutput"]["additionalContext"] == "渡船七点开", out.stderr
    assert [path for path, _ in asked] == ["/v1/health", "/v1/recall"] and json.loads(asked[1][1])["prompt"] == "渡船几点开？"
    assert out.stderr.split() == []


@pytest.mark.parametrize("change", [{"url": "http://127.0.0.1"}, {"url": "https://127.0.0.1:9"}, {"token": "a\r\nX-Agent-Id: b"}])
def test_nothing_is_sent_to_what_is_no_service_address_or_with_a_split_header(change):
    with pytest.raises(ValueError):
        client.call({"url": "http://127.0.0.1:9", "token": "t", **change}, "GET", "/v1/health")


@pytest.mark.parametrize("given, agent, data", [
    (["--agent", "zcode", "--data-dir", "somewhere"], "zcode", "somewhere"), (["--data-dir", "somewhere"], "codex", "somewhere"),
    (["--agent=zcode", "--data-dir=some=where"], "zcode", "some=where"),  # as a person may have written it
    (["--data-dir"], None, None), (["--help", "me"], None, None)])
def test_the_options_an_installer_writes(monkeypatch, given, agent, data):
    monkeypatch.setattr(sys, "argv", ["hook", *given])
    if agent is None:
        with pytest.raises(ValueError):
            adapters.hook_options("codex")
    else:
        assert adapters.hook_options("codex") == (agent, Path(data).resolve())
