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


def found(reason="", context="", **more):
    return {"degraded_reason": reason, "context": context, "stages": {"judge": "failed" if reason else "ran"}, **more}


def test_a_late_recall_is_made_once_for_the_latest_message():
    late, asked = turn_recall.Late(), []

    def recall(answer):
        return lambda prompt: asked.append(prompt) or answer

    late.hold(("t", "s"), "old")
    late.hold(("t", "s"), "new")
    assert late.look(("t", "s"), True, recall(found())) is None and not asked  # the model is loading
    assert late.look(("t", "other"), False, recall(found())) is None and not asked
    assert late.look(("t", "s"), False, recall(found("timeout"))) is None  # not yet: it stays
    assert late.look(("t", "s"), False, recall(found(refused="turn"))) is None  # a subagent's tool: it stays
    assert late.look(("t", "s"), False, recall(found(context="c"))) == found(context="c") and asked == ["new"] * 3
    assert late.look(("t", "s"), False, recall(found())) is None and len(asked) == 3
    late.hold(("t", "s"), "x")
    late.drop(("t", "s"))
    assert late.look(("t", "s"), False, recall(found())) is None and len(asked) == 3


def test_a_late_recall_that_never_comes_is_a_failure(monkeypatch):
    late = turn_recall.Late()
    late.hold(("t", "s"), "x")
    monkeypatch.setattr(turn_recall, "OVERDUE", 0.0)
    answer = late.look(("t", "s"), True, lambda prompt: found("starting"))
    assert "doctor" in turn_recall.arrived(answer, "en")
    assert "nothing stored" in turn_recall.arrived(found(), "en") and turn_recall.arrived(found(context="c"), "en").endswith("c")


def test_the_service_runs_at_full_speed():
    assert full_speed()
