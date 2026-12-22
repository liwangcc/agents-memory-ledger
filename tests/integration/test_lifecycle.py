"""The service as real processes on temporary directories: started on demand, one instance per data directory,
found again after it died, stopped on request and stopped when idle."""
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from agents_memory_ledger import client, lifecycle
from agents_memory_ledger.__main__ import main

SRC = Path(__file__).resolve().parents[2] / "src"


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(SRC))  # the services this test starts import the package from here
    data = tmp_path / "data"
    yield data
    client.stop(data)


def gone(data, within=20.0) -> bool:
    deadline = time.monotonic() + within
    while lifecycle.running(data) and time.monotonic() < deadline:
        time.sleep(0.1)
    return not lifecycle.running(data)


def test_started_on_demand_once_and_stopped(data, capsys):
    assert not lifecycle.running(data) and client.find(data) is None
    service = client.ensure(data)
    assert lifecycle.running(data) and client.ensure(data)["pid"] == service["pid"]
    second = subprocess.run([sys.executable, "-m", "agents_memory_ledger", "service", "run", "--data-dir", str(data)],
                            capture_output=True, text=True, timeout=60)
    assert second.returncode == lifecycle.ALREADY_RUNNING and json.loads(second.stdout)["already_running"]

    assert main(["status", "--data-dir", str(data)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["service"]["running"] and status["service"]["pid"] == service["pid"]
    assert status["database"]["facts"] == 0 and status["clients"] == []
    assert main(["recall", "Where is the red umbrella beside the garden gate?", "--data-dir", str(data)]) == 0
    assert json.loads(capsys.readouterr().out)["count"] == 0
    assert main(["logs", "--data-dir", str(data), "-n", "5"]) == 0
    assert any("/v1/recall 200" in line for line in json.loads(capsys.readouterr().out)["lines"])
    assert main(["restore", str(data / "memory_store.db"), str(data / "memory_store.db")]) == 1  # in use
    capsys.readouterr()

    assert main(["service", "stop", "--data-dir", str(data)]) == 0
    assert json.loads(capsys.readouterr().out) == {"stopped": True, "was_running": True}
    assert not lifecycle.running(data) and not (data / lifecycle.ADDRESS).exists()
    assert main(["status", "--data-dir", str(data)]) == 0
    assert json.loads(capsys.readouterr().out)["service"] == {"running": False}


def test_two_clients_start_one_service(data):
    found = []
    clients = [threading.Thread(target=lambda: found.append(client.ensure(data)["pid"])) for _ in range(2)]
    for thread in clients:
        thread.start()
    for thread in clients:
        thread.join(60)
    assert len(found) == 2 and found[0] == found[1]


def test_a_service_that_died_is_replaced(data):
    first = client.ensure(data)
    stored = client.call(first, "POST", "/v1/tools/call", {"tool": "fact_store", "args": {
        "action": "add", "title": "Red umbrella",
            "content": "The red umbrella is beside the garden gate.", "origin": "said"}})[1]["result"]
    os.kill(first["pid"], signal.SIGTERM)  # on Windows: TerminateProcess, nothing is cleaned up
    assert gone(data) and (data / lifecycle.ADDRESS).exists()  # its address is left behind
    second = client.ensure(data)
    assert second["pid"] != first["pid"] and client.call(second, "GET", "/v1/health")[1]["ok"]
    kept = client.call(second, "POST", "/v1/tools/call", {"tool": "fact_store", "args": {
        "action": "get", "fact_ids": [stored["fact_id"]]}})[1]["result"]
    assert kept["count"] == 1  # what was committed before the kill is there after it


def test_an_idle_service_stops_by_itself(data, monkeypatch):
    for key, value in (("IDLE_SECONDS", "1"), ("HEARTBEAT_SECONDS", "1"), ("STALE_AFTER_SECONDS", "2")):
        monkeypatch.setenv(f"AGENTS_MEMORY_LEDGER__LIFECYCLE__{key}", value)
    service = client.ensure(data)
    assert client.call(service, "POST", "/v1/sessions/connect", {}, agent="codex", instance="codex-1")[0] == 200
    for _ in range(8):  # four seconds of heartbeats: well past idle_seconds, and the service stays
        time.sleep(0.5)
        assert client.call(service, "POST", "/v1/sessions/heartbeat", {}, agent="codex", instance="codex-1")[0] == 200
    assert lifecycle.running(data)
    assert gone(data)  # the heartbeats end: forgotten after two seconds, stopped one second later
    assert not (data / lifecycle.ADDRESS).exists()
    assert "idle: stopping" in (data / lifecycle.LOG).read_text(encoding="utf-8")


def test_a_client_renews_its_lease_after_waiting_through_a_service_restart(data, monkeypatch):
    monkeypatch.setenv("AGENTS_MEMORY_LEDGER__LIFECYCLE__HEARTBEAT_SECONDS", "1")
    first_pid = None
    renewed = threading.Event()
    real_call = client.call

    def record(service, method, path, *args, **kwargs):
        result = real_call(service, method, path, *args, **kwargs)
        if path == "/v1/sessions/heartbeat" and service["pid"] != first_pid and result[0] == 200:
            renewed.set()
        return result

    monkeypatch.setattr(client, "call", record)
    session = client.Session(data, "hermes")
    try:
        assert session.request("GET", "/v1/health")[0] == 200
        first_pid = client.find(data)["pid"]
        assert client.stop(data)
        deadline = time.monotonic() + 8
        while session._service is not None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert session._service is None
        time.sleep(1.2)  # a second heartbeat slot while there is no service to call
        assert session.request("GET", "/v1/health")[0] == 200
        assert renewed.wait(5), "the client's heartbeat thread did not survive the outage"
    finally:
        session.close()


def test_an_idle_client_joins_the_service_another_one_started(data, monkeypatch):
    """An agent that calls no memory tool still keeps the service up after a restart, but never starts one itself."""
    for key, value in (("IDLE_SECONDS", "2"), ("HEARTBEAT_SECONDS", "1"), ("STALE_AFTER_SECONDS", "3")):
        monkeypatch.setenv(f"AGENTS_MEMORY_LEDGER__LIFECYCLE__{key}", value)
    session = client.Session(data, "codex")
    try:
        assert session.request("GET", "/v1/health")[0] == 200
        assert client.stop(data)
        time.sleep(3)
        assert not lifecycle.running(data) and session._service is None
        started = client.ensure(data)["pid"]  # a hook's: it asks once and leaves
        time.sleep(6)  # well past idle_seconds
        assert client.find(data)["pid"] == started == session._service["pid"]
    finally:
        session.close()
    assert gone(data)


def test_no_start_when_the_setting_forbids_it(data, monkeypatch):
    monkeypatch.setenv("AGENTS_MEMORY_LEDGER__LIFECYCLE__START_ON_CLIENT_CONNECT", "false")
    with pytest.raises(client.Unavailable):
        client.ensure(data)
    assert not lifecycle.running(data)


STAND_IN = Path(__file__).with_name("fake_sidecar.py")
ASK = "Where is the red umbrella kept?"


def managed(data, reranker: bool = False) -> tuple[str, int]:
    """memory.toml that has the service run the stand-in sidecar on a free port: (its address, the port)."""
    import socket

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    (data / "models" / "bge-m3").mkdir(parents=True)  # the doctor checks that the model directory is there
    (data / "memory.toml").write_text(
        f'[models.embedding]\nmode = "local"\nurl = "http://127.0.0.1:{port}"\nmodel = "models/bge-m3"\n'
        f"command = [{json.dumps(sys.executable)}, {json.dumps(str(STAND_IN))}]\n"
        + ('\n[models.reranker]\nenabled = true\nmodel = "models/bge-m3"\n' if reranker else ""), encoding="utf-8")
    return f"http://127.0.0.1:{port}", port


def semantic(service, until, within=20.0) -> dict:
    """The service's view of its sidecar, once it is in the state *until*."""
    deadline = time.monotonic() + within
    while (seen := client.call(service, "GET", "/v1/health")[1]["semantic"])["state"] != until:
        assert time.monotonic() < deadline, seen
        time.sleep(0.2)
    return seen


def model_findings(data, tmp_path) -> list:
    from agents_memory_ledger import doctor

    found = doctor.examine(data, tmp_path / "no-codex", tmp_path / "no-hermes")["findings"]
    return [(f["check"], f["level"]) for f in found if f["check"].startswith("models") and f["level"] != "info"]


SHELF = iter(range(1, 1000))


def remember(service, count: int) -> None:
    for number in (next(SHELF) for _ in range(count)):
        added = client.call(service, "POST", "/v1/tools/call", {"tool": "fact_store", "args": {
            "action": "add", "title": f"Shelf {number}",
                "content": f"Synthetic shelf {number} holds the {number}-litre copper kettle.",
            "origin": "said"}}, agent="t")
        assert added[1]["result"]["status"] == "added", added


def test_a_loading_sidecar_is_said_to_be_loading(data, tmp_path, monkeypatch):
    """The sidecar holds its port and answers nothing while it loads: that is a wait, not a failure."""
    managed(data)
    monkeypatch.setenv("FAKE_SIDECAR_LOAD", "6")
    service = client.ensure(data)
    assert semantic(service, "starting")["enabled"] is True
    assert model_findings(data, tmp_path) == [("models.embedding", "warning")]  # exit code 0: nothing to repair
    status, found = client.call(service, "POST", "/v1/recall", {"source": "person", "prompt": ASK, "session_id": "s"})
    assert status == 200 and found["degraded"] and found["degraded_reason"] == "starting", found
    assert semantic(service, "ready")["judge_loaded"] is False
    assert model_findings(data, tmp_path) == []
    status, found = client.call(service, "POST", "/v1/recall", {"source": "person", "prompt": ASK, "session_id": "t"})
    assert status == 200 and not found["degraded"] and found["stages"]["semantic"] == "ran", found


def test_a_recall_waits_for_a_loading_judge_and_says_when_it_did_not_read(data, monkeypatch):
    managed(data, reranker=True)
    monkeypatch.setenv("FAKE_SIDECAR_LOAD", "6")
    service = client.ensure(data)
    client.call(service, "POST", "/v1/tools/call", {"tool": "fact_store", "args": {
        "action": "add", "title": "Red umbrella", "content": "The red umbrella is kept beside the garden gate.",
        "origin": "said"}}, agent="t")

    def recall(source, wait, session):
        return client.call(service, "POST", "/v1/recall", {
            "source": source, "prompt": ASK, "session_id": session, "wait": wait}, agent="t")

    semantic(service, "starting")
    assert recall("person", "soon", "s")[0] == 400
    _, pushed = recall("person", 0, "s")
    assert pushed["count"] == 0 and pushed["degraded_reason"] == "starting", pushed
    assert "still loading" in pushed["context"] == pushed["block"] and "still loading" in pushed["indicator"]
    _, searched = recall("explicit", 0, "e")
    assert searched["count"] == 1 and "did not check this search" in searched["context"], searched
    _, waited = recall("person", 20, "s")
    assert waited["count"] == 1 and waited["stages"]["judge"] == "ran" and not waited["degraded"], waited
    assert "[Memory] " not in waited["context"]


def test_new_facts_are_indexed_between_requests(data, monkeypatch):
    """Without a judge nothing in the sidecar indexes a new fact until a lookup comes: the service asks for it, once
    for each change of the counts, so that the lookup does not wait for the indexing."""
    from agents_memory_ledger import sidecar

    url, _ = managed(data)
    monkeypatch.setenv("FAKE_SIDECAR_FACTS", "3")  # three facts, none indexed, and the stand-in never indexes
    semantic(client.ensure(data), "ready")
    deadline = time.monotonic() + 10
    while not sidecar.health(url)["asked"].get("/sync"):
        assert time.monotonic() < deadline
        time.sleep(0.2)
    time.sleep(2.5)  # the service looks every second: the same counts are not asked about again
    assert sidecar.health(url)["asked"] == {"/sync": 1}


def test_an_index_that_lacks_facts_is_said(data, tmp_path, monkeypatch):
    """The judge reads the index as it is: until every fact is in it, a judged recall is not the whole answer."""
    managed(data, reranker=True)
    monkeypatch.setenv("FAKE_SIDECAR_FACTS", "3")
    service = client.ensure(data)
    seen = semantic(service, "indexing")
    assert seen["judge"] and seen["judge_loaded"] and (seen["facts_indexed"], seen["facts"]) == (0, 3)
    assert model_findings(data, tmp_path) == [("models.index", "warning")]
    added = client.call(service, "POST", "/v1/tools/call", {"tool": "fact_store", "args": {
        "action": "add", "title": "Red umbrella",
            "content": "The red umbrella is kept beside the garden gate.", "origin": "said"}}, agent="t")
    assert added[1]["result"]["status"] == "added", added
    status, found = client.call(service, "POST", "/v1/recall", {"source": "person", "prompt": ASK, "session_id": "s"}, agent="t")
    assert status == 200 and found["count"] == 1 and found["stages"]["judge"] == "ran", found
    assert found["degraded"] and found["degraded_reason"] == "indexing"


@pytest.mark.parametrize("strict, full, pointers", [("-0.5", 1, 2), ("-9", 0, 0)])
def test_the_pointers_are_the_near_misses_of_the_one_reading(data, monkeypatch, strict, full, pointers):
    """The facts the judge read and found near, but not enough to show, are listed: two at most. Those it found far
    off are not listed however close by cosine, nor the close ones it did not read; no fact is read a second time."""
    from agents_memory_ledger import sidecar

    url, _ = managed(data, reranker=True)
    monkeypatch.setenv("FAKE_SIDECAR_STRICT", strict)
    monkeypatch.setenv("FAKE_SIDECAR_CLOSEST", "1")
    service = client.ensure(data)
    semantic(service, "ready")
    remember(service, 6)
    status, found = client.call(service, "POST", "/v1/recall", {
        "source": "person", "session_id": "s", "prompt": "Which shelf holds the copper kettle?"}, agent="t")
    listed = [line for line in found.get("context", "").splitlines() if line[:1] == "#" and "=" in line.split()[0]]
    assert status == 200 and found["stages"]["judge"] == "ran" and found["count"] == full, found
    assert len(listed) == pointers and ("low confidence" in found.get("context", "")) == bool(pointers), found
    assert sidecar.health(url)["asked"]["/judge"] == 1


def test_the_reranker_is_timed_on_the_facts_a_turn_reads(data, tmp_path, monkeypatch):
    """An empty store has nothing for the judge to read: that is said, not taken for a fast judge. With facts, a
    judge too slow for any wait is to be turned off."""
    from agents_memory_ledger import doctor

    def speed() -> list:
        found = doctor.examine(data, tmp_path / "no-codex", tmp_path / "no-hermes")
        assert found["ok"], found
        return [f for f in found["findings"] if f["check"] == "models.speed"]

    managed(data, reranker=True)
    monkeypatch.setenv("FAKE_SIDECAR_JUDGE_DELAY", "1.2")
    service = client.ensure(data)
    semantic(service, "ready")
    lookup, untimed = speed()
    assert lookup["level"] == "info" and lookup["measured"]["wait_ms"] == 400 and "set" not in lookup
    assert untimed["level"] == "info" and "not timed" in untimed["message"] and untimed["fix"] == ""
    assert untimed["set"] == {"models.reranker.enabled": False} and untimed["measured"]["judge_facts"] == 0

    remember(service, 2)  # 1.2 s for two facts: at most 3 s for a turn of five, and half as much again fits
    lookup, some = speed()
    assert some["level"] == "warning" and some["measured"]["judge_facts"] == 2, some
    assert 2900 <= some["measured"]["judge_turn_ms"] <= 4200 and "the 2 facts the store holds" in some["message"]
    (name, wait), = some["set"].items()
    assert name == "recall.semantic_timeout_ms" and 4400 <= wait <= 6300

    remember(service, 4)  # six facts: a whole turn is timed, and fits the judge's own 1.5 s
    lookup, whole = speed()
    assert whole["level"] == "info" and whole["measured"]["judge_facts"] == 5 and "set" not in whole, whole
    assert whole["measured"]["judge_wait_ms"] == 1500 and "a turn of 5 facts" in whole["message"]


def test_a_sidecar_that_changes_hands_is_not_a_slow_reranker(data, tmp_path, monkeypatch):
    """After the three timed lookups the address answers for another store. The reranker's test is not sent, and
    that is said: it is no reason to turn the reranker off."""
    from agents_memory_ledger import doctor, sidecar

    url, _ = managed(data, reranker=True)
    monkeypatch.setenv("FAKE_SIDECAR_FOREIGN_AFTER", "5")  # each of the two adds below asks once, then the three
    service = client.ensure(data)
    semantic(service, "ready")
    remember(service, 2)
    found = doctor.examine(data, tmp_path / "no-codex", tmp_path / "no-hermes")["findings"]
    models = [f for f in found if f["check"].startswith("models")]
    assert [(f["check"], f["level"]) for f in models] == [("models.speed", "info"), ("models.embedding", "warning")]
    assert "stopped answering as this store's sidecar" in models[1]["message"] and "the reranker" in models[1]["message"]
    assert not any("set" in f for f in models) and "/judge" not in sidecar.health(url)["asked"]


def test_a_first_lookup_that_finds_another_stores_sidecar_ends_the_timing(data, tmp_path, monkeypatch):
    from agents_memory_ledger import doctor, sidecar

    url, _ = managed(data)
    monkeypatch.setenv("FAKE_SIDECAR_FOREIGN_AFTER", "1")
    semantic(client.ensure(data), "ready")
    found = doctor.examine(data, tmp_path / "no-codex", tmp_path / "no-hermes")["findings"]
    models = [(f["check"], f["level"]) for f in found if f["check"].startswith("models")]
    assert models == [("models.embedding", "warning")] and any(
        f["check"] == "models.embedding" and "a lookup was not timed" in f["message"] for f in found
    ), found
    # asked how whole its index is, then one lookup, which it answered; none after it changed hands
    assert sidecar.health(url)["asked"] == {"/sync": 1, "/candidates": 1}


def test_a_sidecar_that_does_not_keep_a_connection_is_said_to_be_unusable(data, tmp_path, monkeypatch):
    """It answers for this store, and hangs up after each answer as HTTP/1.0 does. Nothing is asked of it, and
    the service, the recall and the doctor say that, and with what to start it instead."""
    from agents_memory_ledger import doctor, sidecar

    url, _ = managed(data)
    monkeypatch.setenv("FAKE_SIDECAR_HTTP10", "1")
    service = client.ensure(data)
    seen = semantic(service, "incompatible")
    assert "sidecar_server.py" in seen["detail"] and "closes the connection" in seen["detail"], seen
    status, found = client.call(service, "POST", "/v1/recall", {"source": "person", "prompt": ASK, "session_id": "s"})
    assert status == 200 and found["degraded"] and found["degraded_reason"] == "incompatible", found
    report = doctor.examine(data, tmp_path / "no-codex", tmp_path / "no-hermes")
    models = [f for f in report["findings"] if f["check"].startswith("models")]
    assert not report["ok"] and [(f["check"], f["level"]) for f in models] == [("models.embedding", "error")]
    assert "sidecar_server.py" in models[0]["message"] and "{server}" in models[0]["fix"]
    assert sidecar.health(url)["asked"] == {}  # asked who it is, never for work


def test_doctor_tells_how_to_replace_an_unmanaged_incompatible_sidecar(data, tmp_path, monkeypatch):
    from agents_memory_ledger import config, doctor, sidecar

    url, _ = managed(data)
    config.write(data, {"models.embedding.command": []})

    def sees_old_sidecar(address, timeout=2.0):
        assert address == url
        return {"ok": True, "store_id": sidecar.store_id(data / "memory_store.db"), "keeps_connection": False}

    monkeypatch.setattr(sidecar, "health", sees_old_sidecar)
    finding, = [f for f in doctor.examine(data, tmp_path / "no-codex", tmp_path / "no-hermes")["findings"]
                if f["check"] == "models.embedding"]
    assert finding["level"] == "error" and "sidecar_server.py" in finding["message"]
    assert f"stop the sidecar now at {url}" in finding["fix"]


def test_a_reranker_too_slow_for_any_wait_is_to_be_turned_off(data, tmp_path, monkeypatch):
    from agents_memory_ledger import doctor

    managed(data, reranker=True)
    monkeypatch.setenv("FAKE_SIDECAR_JUDGE_DELAY", "5")  # half as much again is more than an agent waits for recall
    service = client.ensure(data)
    semantic(service, "ready")
    remember(service, 5)
    found = doctor.examine(data, tmp_path / "no-codex", tmp_path / "no-hermes")
    slow = [f for f in found["findings"] if f["check"] == "models.speed" and f["level"] == "warning"]
    assert found["ok"] and len(slow) == 1 and slow[0]["set"] == {"models.reranker.enabled": False}, found
    assert slow[0]["fix"].startswith("agents-memory-ledger config --set models.reranker.enabled false")


def test_the_doctor_asks_no_work_of_a_sidecar_it_did_not_just_see(data, tmp_path, monkeypatch):
    """The doctor's own look at the address gets no answer (a broken connection), while the service saw the
    sidecar a moment ago. What answers there next may be another store's: nothing is sent on the service's word."""
    from agents_memory_ledger import doctor, sidecar

    url, _ = managed(data)
    semantic(client.ensure(data), "ready")
    answer, calls = sidecar.health, []

    def once_broken(address, timeout=2.0):
        calls.append(address)
        return None if len(calls) == 1 else answer(address, timeout)

    monkeypatch.setattr(sidecar, "health", once_broken)
    found = doctor.examine(data, tmp_path / "no-codex", tmp_path / "no-hermes")["findings"]
    models = [(f["check"], f["level"]) for f in found if f["check"].startswith("models")]
    assert models == [("models.embedding", "warning")] and any(
        f["check"] == "models.embedding" and "did not answer just now" in f["message"] for f in found
    ), found
    monkeypatch.undo()
    assert sidecar.health(url)["asked"] == {}  # no index request, no lookup


def test_a_sidecar_of_another_store_is_not_used(data, tmp_path, monkeypatch):
    from agents_memory_ledger import doctor, sidecar

    url, port = managed(data)
    other = subprocess.Popen([sys.executable, str(STAND_IN)], env={
        **os.environ, "SEMANTIC_PORT": str(port), "FAKE_SIDECAR_STORE": "the store of another profile"})
    try:
        service = client.ensure(data)
        assert semantic(service, "foreign")["state"] == "foreign"
        status, found = client.call(service, "POST", "/v1/recall", {"source": "person", "prompt": ASK, "session_id": "s"})
        assert status == 200 and found["degraded"] and found["degraded_reason"] == "foreign", found
        report = doctor.examine(data, tmp_path / "no-codex", tmp_path / "no-hermes")
        assert not report["ok"] and model_findings(data, tmp_path) == [("models.embedding", "error")]
        assert "indexes another store" in (data / lifecycle.LOG).read_text(encoding="utf-8")
        assert sidecar.health(url)["asked"] == {}  # the other store's sidecar got no request for work, from anyone
        assert client.stop(data) and other.poll() is None  # not the service's to stop
    finally:
        other.kill()
        other.wait(10)


def test_the_service_runs_and_stops_its_sidecar(data, tmp_path, monkeypatch):
    from agents_memory_ledger import doctor, sidecar

    url, port = managed(data)
    seen = tmp_path / "seen.json"
    monkeypatch.setenv("FAKE_SIDECAR_SEEN", str(seen))
    assert sidecar.health(url) is None

    service = client.ensure(data)
    deadline = time.monotonic() + 20
    while sidecar.health(url) is None and time.monotonic() < deadline:
        time.sleep(0.1)
    database = data / "memory_store.db"
    given = json.loads(seen.read_text(encoding="utf-8"))
    assert given["SEMANTIC_DB"] == str(database.resolve()) and given["SEMANTIC_STORE_ID"] == sidecar.store_id(database)
    assert given["SEMANTIC_CLIENT_PID"] == str(service["pid"])  # the sidecar leaves by itself if the service dies
    assert given["SEMANTIC_MODEL"] == str((data / "models" / "bge-m3").resolve()) and given["SEMANTIC_PORT"] == str(port)

    found = doctor.examine(data, tmp_path / "no-codex", tmp_path / "no-hermes")
    timed = [f for f in found["findings"] if f["check"].startswith("models")]
    assert [(f["check"], f["level"]) for f in timed] == [("models.speed", "info")], found  # said, nothing to do
    assert timed[0]["measured"]["lookup_ms"] < 400 and "recall waits 400 ms" in timed[0]["message"]
    recalled = client.call(service, "POST", "/v1/recall", {"source": "person", "prompt": "Where is the red umbrella kept?", "session_id": "s"})
    assert recalled[0] == 200 and recalled[1]["degraded"] is False
    assert semantic(service, "ready") == {
        "enabled": True, "judge": False, "degraded": False, "state": "ready", "store_id": sidecar.store_id(database),
        "device": "cpu", "facts_indexed": 0, "facts": 0, "judge_loaded": False, "reminder_loaded": False}

    assert client.stop(data)
    deadline = time.monotonic() + 15
    while sidecar.health(url) is not None and time.monotonic() < deadline:
        time.sleep(0.1)
    assert sidecar.health(url) is None  # stopped with the service
    assert "sidecar started" in (data / lifecycle.LOG).read_text(encoding="utf-8")


@pytest.mark.parametrize("device, by", [("cuda", "adapter"), ("cpu", "")])
def test_the_reminder_adapter_rides_the_rerankers_base_on_cuda(data, tmp_path, monkeypatch, device, by):
    """[models.reminder] adapter: the sidecar is given the reranker's base and both adapters. On CUDA it says it holds
    the reminder's, and a message that one takes for stating something to keep brings the reminder. On a CPU it holds
    none: the library is asked (the stand-in embeds nothing), and the doctor says why, with nothing to repair."""
    from agents_memory_ledger import doctor

    managed(data, reranker=True)
    with (data / "memory.toml").open("a", encoding="utf-8") as file:  # [models.reranker] is its last table
        file.write('adapter = "models/recall.safetensors"\n\n[models.reminder]\nenabled = true\nadapter = "models/keep-lora"\n')
    (data / "models" / "recall.safetensors").touch()
    (data / "models" / "keep-lora").mkdir()
    seen = tmp_path / "seen.json"
    monkeypatch.setenv("FAKE_SIDECAR_SEEN", str(seen))
    monkeypatch.setenv("FAKE_SIDECAR_DEVICE", device)
    service = client.ensure(data)
    assert semantic(service, "ready")["reminder_loaded"] is (device == "cuda")
    given = json.loads(seen.read_text(encoding="utf-8"))
    assert given["SEMANTIC_JUDGE_ADAPTER"] == str((data / "models" / "recall.safetensors").resolve())
    assert given["SEMANTIC_KEEP_ADAPTER"] == str((data / "models" / "keep-lora").resolve())

    def reminded(prompt):
        return client.call(service, "POST", "/v1/recall", {"source": "person", "prompt": prompt, "session_id": "s"})[1]["reminded"]

    assert reminded("We keep every copper kettle on the top shelf.") == by and reminded(ASK) == ""
    saving = client.call(service, "GET", "/v1/diagnostics")[1]["saving"]
    assert (saving["by_adapter"], saving["by_meaning"]) == (int(device == "cuda"), 0), saving
    found = doctor.examine(data, tmp_path / "no-codex", tmp_path / "no-hermes")["findings"]
    assert [f["level"] for f in found if f["check"] == "models.reminder"] == ([] if device == "cuda" else ["info"])
