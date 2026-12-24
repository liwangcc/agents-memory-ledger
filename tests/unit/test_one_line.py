"""One recall's requests to the sidecar go over one connection, on which it said once whose store it indexes."""
import http.client
import threading

import pytest

from agents_memory_ledger import sidecar as models
from test_core import BY_MEANING, _Sidecar, semantic_memory
from test_sidecar_judge import server  # noqa: F401  the fixture


def test_a_recall_asks_once_who_answers(tmp_path):
    memory, sidecar, fact = semantic_memory(tmp_path, judge=True)
    sidecar.answers["/judge"] = {"facts": [{"fact_id": fact, "cos": 0.9, "rank": 0, "strict": 5.0}]}
    try:
        for session in ("the readiness asked again", "the readiness known"):
            said, asked = sidecar.said, len(sidecar.asked)
            found = memory.recall(BY_MEANING, agent="codex", session_id=session, source="person")
            assert found["fact_ids"] == [fact] and found["stages"]["judge"] == "ran" and not found["degraded"]
            assert sidecar.asked[asked:] == ["/sync", "/judge"] and sidecar.said == said + 1
        assert memory._line.held is None  # closed with the recall: a request of another kind opens its own
        said = sidecar.said
        memory._ask("/sync", {"limit": 0}, 1.0)
        memory._ask("/sync", {"limit": 0}, 1.0)
        assert sidecar.said == said + 2
    finally:
        memory.close()
        sidecar.close()


def test_a_line_closed_between_two_requests_costs_no_facts(tmp_path, monkeypatch):
    """A sidecar that drops the connection after /sync: the request comes again on a new one."""
    memory, sidecar, fact = semantic_memory(tmp_path, judge=True)
    sidecar.answers["/judge"] = {"facts": [{"fact_id": fact, "cos": 0.9, "rank": 0, "strict": 5.0}]}
    over, broken = models.Line._over, []

    def once(line, connection, route, *more):
        if route == "/judge" and broken:
            connection.close()
            raise broken.pop()
        return over(line, connection, route, *more)

    monkeypatch.setattr(models.Line, "_over", once)
    try:
        for error in (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):  # by system and by moment
            broken.append(error("synthetic"))
            said = sidecar.said
            found = memory.recall(BY_MEANING, agent="codex", session_id=error.__name__, source="person")
            assert found["fact_ids"] == [fact] and not found["degraded"] and not broken
            assert sidecar.said == said + 2  # asked again who answers, before anything is sent
    finally:
        memory.close()
        sidecar.close()


def test_a_line_that_broke_is_opened_again_and_asked_again(monkeypatch):
    sidecar, line = _Sidecar("this store"), models.Line()
    try:
        assert line.send(sidecar.url, "this store", "/sync", {}, 1.0)[0] == 200 and sidecar.said == 1
        sidecar.answers["/sync"] = (500, {"error": "synthetic"})
        assert line.send(sidecar.url, "this store", "/sync", {}, 1.0)[0] == 500 and sidecar.said == 1  # an answer all the same
        sidecar.delay = 0.6
        with pytest.raises(TimeoutError):
            line.send(sidecar.url, "this store", "/sync", {}, 0.1)
        sidecar.delay = 0.0
        assert line.send(sidecar.url, "this store", "/sync", {}, 1.0)[0] == 500 and sidecar.said == 2
        line.close()
        sidecar.store = "the store of another profile"
        asked = len(sidecar.asked)
        assert line.health(sidecar.url, "this store", 1.0, {}) is None
        with pytest.raises(models.Foreign):
            line.send(sidecar.url, "this store", "/sync", {}, 1.0)
        assert len(sidecar.asked) == asked  # nothing was sent to it
    finally:
        line.close()
        sidecar.close()


def test_memory_is_given_back_when_the_line_closes_and_not_between_its_requests(server, monkeypatch):  # noqa: F811
    given_back, closed = [], threading.Event()
    monkeypatch.setattr(server, "release", lambda: (given_back.append("released"), closed.set()))
    monkeypatch.setitem(server.STATE, "ready", True)
    monkeypatch.setattr(server, "sync", lambda limit: ([], limit, 0))  # as many embedded as it was asked for
    monkeypatch.setattr(server, "sync_and_candidates", lambda *_: ([], 0, 3))  # a recall without a judge: the message alone
    with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as httpd:
        threading.Thread(target=httpd.serve_forever, daemon=True).start()

        def line(*embedded, route="/sync"):
            connection = http.client.HTTPConnection("127.0.0.1", httpd.server_port, timeout=5)
            for n in embedded:
                connection.request("POST", route, b'{"limit": %d}' % n, {"Content-Type": "application/json"})
                assert connection.getresponse().read() and not given_back
            connection.close()

        line(0, 0)  # no model ran
        assert not closed.wait(0.3)
        line(2, 0, 1)
        assert closed.wait(5) and given_back == ["released"]
        given_back.clear()
        closed.clear()
        line(0, route="/candidates")
        assert closed.wait(5) and given_back == ["released"]
        httpd.shutdown()
