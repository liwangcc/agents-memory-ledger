from agents_memory_ledger import turn_recall
from agents_memory_ledger.engine.semantic.power import full_speed


def test_a_hook_that_got_no_answer_says_so(monkeypatch, tmp_path):
    asked = []

    def away(data_dir, wait):
        asked.append(wait)
        raise turn_recall.client.Unavailable

    monkeypatch.setattr(turn_recall.client, "ensure", away)
    found = turn_recall.ask(tmp_path, {"prompt": "x", "session_id": "s", "source": "unverified"}, "codex", 7.0)
    assert "did not answer in time" in found["context"] and found["indicator"] and asked == [5.0]
    assert turn_recall.ask(tmp_path, {"prompt": "x", "session_id": "s", "source": "background"}, "codex", 7.0) == {}


def test_a_hook_leaves_the_lookup_its_time(monkeypatch, tmp_path):
    sent = {}
    monkeypatch.setattr(turn_recall.client, "ensure", lambda data_dir, wait: {})
    monkeypatch.setattr(turn_recall.client, "call",
                        lambda *args, agent, timeout: sent.update(args[3], timeout=timeout) or (200, {"context": "c"}))
    assert turn_recall.ask(tmp_path, {"source": "unverified"}, "zcode", 14.0) == {"context": "c"}
    assert 11.5 < sent["wait"] <= 12 and 13.5 < sent["timeout"] <= 14


def test_the_service_runs_at_full_speed():
    assert full_speed()
