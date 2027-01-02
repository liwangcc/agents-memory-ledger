"""What the 4B (engine/semantic/chosen.py) is told of a host that leaves something out: one that never hands in the reply a
message answers, and one that can put nothing beside a tool's result. Without a model."""
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents_memory_ledger import adapters, client, core, turn_recall
from agents_memory_ledger.adapters import antigravity, codex_hook
from agents_memory_ledger.core import nothing
from agents_memory_ledger.engine.semantic import acting, chosen
from agents_memory_ledger.service import Service
from test_chosen import ADAPTER, MESSAGE, RULE, gives, judge, picks, short  # noqa: F401  picks: the fixture
from test_said_before import REPLY, judged  # noqa: F401  the fixture
from test_sidecar_judge import server  # noqa: F401  the fixture

PROMPT = "where does the second one stand"


def test_each_kind_of_message_has_the_bars_of_its_own(server, monkeypatch):  # noqa: F811
    """By the size of the store, and before that by a host that never hands in what the message answers. An act has one pair."""
    monkeypatch.setattr(chosen, "WIDE", 60), monkeypatch.setattr(server.chosen, "WIDE", 60)
    rule = RULE._replace(wide=(3.0, 4.0), unheard=(5.0, 6.0))
    alone = {k: v for k, v in MESSAGE.items() if k not in ("before", "nearer", "behind")}

    def bars(body, count, rule=rule):
        return judge(server, monkeypatch, body, rule=rule, count=count)[0]["bars"]

    assert bars(MESSAGE, 61) == (1.0, 2.5) and bars(MESSAGE, 62) == (3.0, 4.0)  # 60 and 61 of them trusted
    assert bars(alone, 30) == (1.0, 2.5) and bars(alone, 100) == (3.0, 4.0)  # no reply, and the host would have said one
    assert bars({**alone, "unheard": True}, 30) == bars({**alone, "unheard": True}, 100) == (5.0, 6.0)
    act = {**MESSAGE, "message": None, "query": "psql -f x.sql", "had": [], "unheard": True}
    assert bars({**act, "held": False}, 100) == (.5, 1.5) and bars({**act, "held": True}, 30) == (1.5, 1.5)
    assert bars({**alone, "unheard": True}, 100, RULE) == (1.0, 2.5)  # a rule that says nothing of them
    read = lambda text: -4.0 if short(text) else 4.5 if "fact 7." in text else 3.5 if "fact 9." in text else -4.0  # noqa: E731
    assert [judge(server, monkeypatch, body, read=read, rule=rule, count=count)[0]["give"] for body, count in (
        (alone, 30), (alone, 100), ({**alone, "unheard": True}, 30))] == [[7, 9], [7], []]


def test_a_message_says_so_where_its_host_left_out_what_it_answers(picks):  # noqa: F811
    """By what its host's adapter says, and not by the reply that is not there: the first message of any session has none."""
    picks.more = gives()
    said = lambda prompt, before="", **k: (picks.ask(prompt, before, **k), "unheard" in picks.asked_for()[-1])[1]  # noqa: E731
    assert said(PROMPT, unheard=True) is False  # the session's first
    assert said("and where is the third one", unheard=True) is True
    assert said("and where is the fourth one") is False and said("what of the fifth one", REPLY, unheard=True) is False
    picks.more = {"busy": True}
    assert said("where does the sixth one stand", unheard=True) is True
    picks.more = gives()
    assert said("where does the sixth one stand", unheard=True, late=True) is True  # looked up again after a tool
    picks.memory.while_acting("write_file: one", agent="t", session_id="s", changes=True)
    assert "held" in picks.asked_for()[-1] and "unheard" not in picks.asked_for()[-1]
    once = lambda **k: picks.memory.recall(PROMPT, agent="t", session_id="new", source="person", unheard=True, **k)  # noqa: E731
    picks.more = {"busy": True}
    once()
    picks.more = gives()
    once(late=True)
    assert "unheard" not in picks.asked_for()[-1]  # still the session's first


def test_the_2b_is_not_told(judged):  # noqa: F811
    for prompt in (PROMPT, "and where is the third one"):
        judged.ask(prompt, "", unheard=True)
    assert judged.sent and not any("unheard" in (body or {}) for _, body in judged.sent)


def test_the_service_hears_it_from_the_request_and_keeps_it_for_a_late_recall(monkeypatch):
    service, seen = Service.__new__(Service), []

    def recall(prompt, **k):
        seen.append(k.get("unheard", False))
        return {**nothing(), "stages": {"judge": "ok"}} if k.get("late") else {
            **nothing(), "degraded": True, "degraded_reason": "timeout", "stages": {"judge": "failed"}}

    service.memory = SimpleNamespace(recall=recall, hands_over=lambda *a: False, hears_acts=lambda: True, slow_judge=True,
                                     updates=lambda **k: {"notice": "", "fact_ids": []})
    service.late, service.replies, service.semantic = turn_recall.Late(), turn_recall.Replies(), {"state": "ready"}
    service.stopping, service._guard, service._sessions = threading.Event(), threading.Lock(), turn_recall.OrderedDict()
    service.config = SimpleNamespace(values={"recall": {"enabled": True, "unverified_turns": "recall", "trivial_prompts": "skip"},
                                             "models": {"reranker": {"enabled": True, "profile": chosen.PROFILE}}})
    ask = lambda **data: service._recall({"agent": "t", "data": {"prompt": PROMPT, "session_id": "s", **data}})  # noqa: E731
    for data in ({}, {"unheard": "yes"}, {"unheard": 1}, {"unheard": True}):
        ask(**data)
    assert seen == [False, False, False, True]
    service._updates({"agent": "t", "data": {"session_id": "s"}})
    assert seen[-1] is True and len(seen) == 5


def test_an_adapter_says_it_if_and_only_if_it_does_not_hand_in_a_reply(tmp_path, monkeypatch):
    """Antigravity's, whose hooks are not given one, where it found none: test_antigravity_reply.py."""
    sent, home = [], Path(adapters.__file__).parent
    for name in ("codex_hook.py", "hermes_plugin/__init__.py", "opencode_plugin/server.js", "dsh_plugin/index.js"):
        text = (home / name).read_text("utf-8")
        assert ("unheard" in text) is not ("/v1/replied" in text or '"before": reply' in text), name
    monkeypatch.setattr(turn_recall.client, "ensure", lambda data_dir, wait: {"token": "t"})
    monkeypatch.setattr(turn_recall.client, "call", lambda service, method, path, body, agent, timeout: sent.append(body) or (200, {"context": ""}))
    antigravity.answer({"conversationId": "c", "lastUserInput": PROMPT, "invocationNum": 0}, tmp_path, "antigravity")
    for agent in ("codex", "claude-code", "zcode"):
        codex_hook.answer({"hook_event_name": "UserPromptSubmit", "session_id": "c", "prompt": PROMPT}, tmp_path, agent)
    assert [body.get("unheard") for body in sent] == [True, None, None, None]


@pytest.fixture
def later(picks):  # noqa: F811
    """The 4B behind a host that asks for what was found before its next model call (Antigravity)."""
    picks.more = gives()
    picks.ask("add that table too, please", "")
    picks.tell = lambda act: (picks.memory.act_later(act, agent="t", session_id="s", wrote=["x.sql"]), picks.memory.acting.settled("t:s", 10))
    picks.next_call = lambda: picks.memory.acted(agent="t", session_id="s")["fact_ids"]
    picks.window = lambda: [fact for fact, *_ in picks.memory._sessions.repeats.get("t:s") or ()]
    return picks


def test_what_the_4b_finds_for_a_tool_waits_and_counts_for_the_next_tool_s_bar(later, monkeypatch):
    """As in a host that is given it at once: the next act has a higher bar, and does not read it again."""
    umbrella, telescope, meeting = later.memory.ids
    later.more = gives(telescope)
    later.tell("write_file: one")
    first = later.asked_for()[-1]
    assert (first["held"], first["had"], first["before"]) == (False, [], "add that table too, please") and later.window() == []
    later.more = gives(umbrella)
    later.tell("write_file: two")
    assert (later.asked_for()[-1]["held"], later.asked_for()[-1]["had"]) == (True, [telescope])
    asked = len(later.asked_for())
    later.tell("write_file: three")  # two wait, as many as a turn is given: a third is not looked up
    assert len(later.asked_for()) == asked and acting.MOST == 2
    assert later.next_call() == [telescope, umbrella] and sorted(later.window()) == sorted([telescope, umbrella]) and later.next_call() == []
    picked = later.memory.acting.next("t:s", "write_file: four", True)
    assert picked == ("", 0)  # the turn has had its share


def test_the_bars_hold_for_a_tool_that_is_looked_up_behind_its_host_s_back(later, monkeypatch):
    """Of what may be shown, as for any other host; and as long as the 4B may take for an act."""
    umbrella, telescope, meeting = later.memory.ids
    allowed, waits, other = later.provider._recallable, [], later.provider.transport
    monkeypatch.setattr(later.provider, "_recallable", lambda f: f["fact_id"] != umbrella and allowed(f))
    monkeypatch.setattr(later.provider, "transport", lambda route, body, timeout: waits.append((route, timeout)) or other(route, body, timeout))
    later.more = {"chosen": [{"fact_id": umbrella, "strict": 4.0}, {"fact_id": telescope, "strict": 1.5}, {"fact_id": meeting, "strict": 1.4}], "bars": [1.0, 2.5]}
    later.tell("write_file: one")
    assert later.next_call() == [telescope]
    assert dict(waits)["/judge"] == pytest.approx(max(core._ACT_LATER, acting.LONGER[chosen.PROFILE]), abs=.3)
    later.more = {"busy": True}
    later.tell("write_file: two")
    assert later.next_call() == [] and later.provider._no_act == 0.0  # and the next one is looked up


def test_antigravity_s_hook_takes_what_was_found_within_its_own_seven_seconds(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(antigravity.client, "find", lambda data_dir: {"token": "t"})
    monkeypatch.setattr(antigravity.client, "call", lambda service, method, path, body, agent, timeout: sent.append((body, timeout)) or (200, {"notice": ""}))
    antigravity.answer({"conversationId": "c", "invocationNum": 1}, tmp_path, "antigravity")
    assert sent == [({"session_id": "c", "within": 7.0}, 7.0)] and client.TOOL_WAIT + core._ACT_WAIT == 7.0
