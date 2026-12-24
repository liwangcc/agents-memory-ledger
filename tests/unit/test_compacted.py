"""A host sums a long session up, and what memory had given it goes with the rest: it is given again (Memory.compacted)."""
import json
import re
import threading
from types import SimpleNamespace

import pytest

from agents_memory_ledger import client, core
from agents_memory_ledger import config as settings
from agents_memory_ledger.adapters import codex_hook, install
from agents_memory_ledger.core import Memory
from agents_memory_ledger.service import Service
from conftest import add, versions

UMBRELLA, TELESCOPE = "Where is the red umbrella beside the garden gate?", "Is the copper telescope in the cedar cabinet?"
EVENT = {"hook_event_name": "SessionStart", "source": "compact", "session_id": "s-1"}


@pytest.fixture
def talk(memory):
    ask = lambda prompt, session="s", turn="", **k: memory.recall(prompt, agent="codex", session_id=session, source="person", turn_id=turn, **k)["fact_ids"]
    return SimpleNamespace(memory=memory, ask=ask, again=lambda session="s", **k: memory.compacted(agent="codex", session_id=session, **k))


def test_what_the_last_turns_were_given_comes_again_and_once(talk):
    umbrella, telescope, meeting = talk.memory.ids
    assert talk.ask(UMBRELLA, turn="t-1") == [umbrella] and talk.ask(TELESCOPE, turn="t-2") == [telescope]
    assert talk.ask(UMBRELLA, turn="t-3") == []  # in the model's sight, as far as the service knows
    found = talk.again()
    assert found["fact_ids"] == [telescope, umbrella] and found["count"] == 2  # the newest first
    assert found["context"].startswith(core._AGAIN_SAYS) and re.search(rf"#{telescope} \[[\d.]+ rev \d+\]", found["context"]) and "</memory-context>" in found["context"]
    assert found["block"].startswith(core._AGAIN_SAYS) and "memory-context" not in found["block"]
    assert talk.ask(UMBRELLA, turn="t-4") == [] and talk.ask(TELESCOPE, turn="t-5") == []  # there again
    assert talk.again()["fact_ids"] == [telescope, umbrella]  # and after the next one too
    assert talk.again("another")["context"] == "" and "codex:another" not in talk.memory._history


def test_it_joins_the_turn_there_is_and_what_comes_next_is_newer(talk):
    umbrella, telescope, meeting = talk.memory.ids
    for n in range(4):
        talk.ask(UMBRELLA if n == 0 else TELESCOPE if n == 1 else "What does the calendar say?", turn=f"t-{n}")
    before = len(talk.memory._history["codex:s"])
    talk.again()
    assert talk.memory._history["codex:s"] == [[telescope, umbrella], []] and before == 4
    talk.memory.call("fact_store", {"action": "get", "fact_ids": [meeting]}, agent="codex", session_id="s")  # in the same turn
    assert talk.memory._history["codex:s"] == [[telescope, umbrella], [meeting]]
    assert talk.again()["fact_ids"] == [meeting, telescope, umbrella]
    # a change to one of them is told in the middle of that turn, as to any fact it was given
    text = "The red umbrella is behind the garden gate now."
    assert talk.memory.call("fact_store", {"action": "update", "fact_id": umbrella, "content": text, "expect": versions(talk.memory, umbrella)},
                            talk.memory.preview("fact_store", {"action": "update", "fact_id": umbrella, "content": text, "expect": versions(talk.memory, umbrella)}))
    assert talk.memory.updates(agent="codex", session_id="s", turn_id="t-3")["fact_ids"] == [umbrella]


def test_what_changed_among_them_is_told_for_the_summary_may_tell_it_as_it_was(talk):
    umbrella, telescope, _ = talk.memory.ids
    talk.ask(UMBRELLA), talk.ask(TELESCOPE)
    store = talk.memory.provider.store
    store.change_fact(umbrella, "The red umbrella is in the hall."), store.forget_fact(telescope)
    found = talk.again()
    assert "copper telescope" not in found["context"] and "beside the garden gate" not in found["context"]
    assert found["fact_ids"] == [umbrella] and found["context"].count("in the hall") == 1  # its text comes once
    for form in ("context", "block"):
        assert f"#{umbrella} (above, as now); #{telescope} is not in the store" in found[form]
    assert "[Memory update" not in talk.again()["context"]  # once
    store.change_fact(umbrella, "The red umbrella is in the attic.")
    assert talk.again(held=[umbrella])["fact_ids"] == [umbrella]  # what the host still sends of it is old
    assert talk.again(held=[umbrella])["fact_ids"] == []
    store.change_fact(umbrella, "The red umbrella is in the shed.")
    assert talk.memory.updates(agent="codex", session_id="s")["fact_ids"] == [umbrella]  # told with a tool's result, which goes too
    assert talk.again(held=[umbrella])["fact_ids"] == [umbrella]


def test_as_much_as_a_hook_may_say_and_what_changed_first(memory):
    """Codex puts anything above 2,500 tokens, of four bytes each, in a file, and shows the model its ends alone."""
    facts = [add(memory, f"第{n}号仓库的货架清单：" + "左数第三排放螺丝和垫片，" * 34, [f"第{n}号仓库"]) for n in range(24)]
    memory.standing("答复一律用中文。" * 150)
    who = dict(agent="codex", session_id="s")
    for at in range(0, 24, 5):
        memory.recall("What does the calendar say?", source="person", **who)
        memory.call("fact_store", {"action": "get", "fact_ids": facts[at:at + 5]}, **who)
    for fact in facts[:22]:
        memory.provider.store.change_fact(fact, f"编号{fact}的清单改过了：" + "右数第二排放螺丝和垫片，" * 34)
    found = memory.compacted(**who)
    assert 0 < found["count"] < core._AGAIN and set(found["fact_ids"]) <= set(facts[:22])
    assert len(found["context"].encode()) <= core._AGAIN_BYTES <= 2500 * 4 and "says something else now" in found["context"]
    told = 22 - found["count"]
    assert f"and {told - core._NEWS} older ones" in found["context"] if told > core._NEWS else "older ones" not in found["context"]


def test_what_recall_would_not_show_does_not_come_again(talk):
    umbrella, telescope, _ = talk.memory.ids
    talk.ask(UMBRELLA), talk.ask(TELESCOPE)
    with talk.memory.provider.store._tx():
        talk.memory.provider.store._write("UPDATE facts SET trust_score = 0.1 WHERE fact_id = ?", (umbrella,))
    assert talk.again()["fact_ids"] == [telescope]


def test_what_the_agent_looked_up_itself_comes_again_too(talk):
    umbrella, telescope, _ = talk.memory.ids
    talk.ask(UMBRELLA), talk.ask("What does the calendar say?")
    assert talk.memory.recall(TELESCOPE, agent="codex", session_id="s", source="explicit")["fact_ids"] == [telescope]
    assert talk.again()["fact_ids"] == [telescope, umbrella]  # by when it was
    talk.ask(UMBRELLA, "t")
    for n in range(8):
        talk.memory.recall("ok", agent="codex", session_id="t", source="person", skip_trivial=True, turn_id=f"t-{n}")
    assert talk.ask(UMBRELLA, "t") == [] and talk.again("t")["fact_ids"] == [umbrella]


def test_a_session_that_goes_on_under_another_id_takes_them_along(talk):
    umbrella, telescope, _ = talk.memory.ids
    talk.ask(UMBRELLA, "old"), talk.ask(TELESCOPE, "old")
    talk.memory.recall("", agent="codex", session_id="new", source="person")  # Hermes tells of a message first
    found = talk.memory.compacted(agent="codex", session_id="new", was="old")
    assert found["fact_ids"] == [telescope, umbrella] and talk.ask(UMBRELLA, "new") == []
    talk.memory.provider.store.change_fact(umbrella, "The red umbrella is in the hall.")
    assert talk.memory.updates(agent="codex", session_id="new")["fact_ids"] == [umbrella]
    assert talk.again("old")["context"] == ""


def test_what_the_host_still_sends_is_not_said_twice(talk):
    umbrella, telescope, _ = talk.memory.ids
    talk.ask(UMBRELLA), talk.ask(TELESCOPE)
    assert talk.again(held=[telescope, 999])["fact_ids"] == [umbrella]
    assert talk.ask(TELESCOPE) == [] and talk.memory._recalled["codex:s"] == [umbrella, telescope]  # it is in sight


def test_so_many_facts_and_characters_and_the_rest_may_come_with_a_message(talk, monkeypatch):
    umbrella, telescope, _ = talk.memory.ids
    talk.ask(UMBRELLA), talk.ask(TELESCOPE)
    monkeypatch.setattr(core, "_AGAIN", 1)
    assert talk.again()["fact_ids"] == [telescope] and talk.ask(UMBRELLA) == [umbrella]
    monkeypatch.setattr(core, "_AGAIN", 8)
    whole = talk.again()
    assert whole["count"] == 2
    monkeypatch.setattr(core, "_AGAIN_BYTES", len(whole["context"]) - 1)
    assert talk.again()["fact_ids"] == whole["fact_ids"][:1]


def test_the_standing_memory_comes_again_where_it_had_been_shown(talk):
    talk.memory.standing("Answer in Chinese.")
    assert "Answer in Chinese." not in talk.again()["context"]  # its first message brings it
    said = lambda: talk.memory.recall("What does the calendar say?", agent="codex", session_id="s", source="person")["context"]
    assert "Answer in Chinese." in said() and said() == ""
    assert talk.again(standing=False)["context"] == "" and said() == ""  # a host that keeps it in its system prompt
    assert "Answer in Chinese." in talk.again()["context"] and said() == ""
    talk.memory.standing("")
    assert talk.again()["context"] == "" and "no longer hold" in said()  # the summary may still tell the old lines


def test_a_new_service_still_knows_what_to_give(memory):
    umbrella = memory.ids[0]
    memory.recall(UMBRELLA, agent="codex", session_id="s", source="person", turn_id="t-1")
    memory.close()
    again = Memory(memory.data_dir)
    try:
        assert again.compacted(agent="codex", session_id="s")["fact_ids"] == [umbrella]
        assert again.recall(UMBRELLA, agent="codex", session_id="s", source="person", turn_id="t-2")["fact_ids"] == []
    finally:
        again.close()


def test_an_engine_at_work_is_not_waited_for_long(talk, monkeypatch):
    umbrella, telescope, _ = talk.memory.ids
    talk.ask(UMBRELLA), talk.ask(TELESCOPE)
    monkeypatch.setattr(core, "_AGAIN_WAIT", .1)
    entered, leave = threading.Event(), threading.Event()

    def work():
        with talk.memory._access.exclusive():
            entered.set(), leave.wait(10)

    worker = threading.Thread(target=work)
    worker.start(), entered.wait(10)
    found = talk.again()
    assert found["busy"] and found["context"] == ""
    leave.set(), worker.join()
    talk.memory.provider.store.change_fact(telescope, "The copper telescope is in the attic.")
    assert talk.ask(UMBRELLA) == [umbrella] and talk.ask(UMBRELLA) == []  # its next message may bring it
    told = talk.memory.updates(agent="codex", session_id="s")  # and what changed is told all the same, to be read as it is by then
    assert told["fact_ids"] == [telescope] and "read it again" in told["notice"] and "attic" not in told["notice"]
    assert talk.again()["fact_ids"] == [umbrella] and talk.ask(UMBRELLA) == []


def test_the_service_answers_a_host_that_summed_a_session_up(tmp_path):
    service = Service(settings.load(tmp_path / "data", {}), "t")
    ask = lambda path, **body: service.handle("POST", path, {"X-Agent-Id": "codex", "X-Agent-Instance": "i", "Authorization": "Bearer t"}, json.dumps(body).encode())
    umbrella = add(service.memory, "The red umbrella is beside the garden gate.", ["umbrella"])
    ask("/v1/recall", prompt=UMBRELLA, session_id="s-1", source="person")
    assert ask("/v1/compacted", session_id="s-1")[1]["fact_ids"] == [umbrella]
    assert ask("/v1/compacted")[0] == 400 == ask("/v1/compacted", session_id="s-1", held="all")[0] == ask("/v1/compacted", session_id="s-1", source=7)[0]
    assert ask("/v1/compacted", session_id="\ud800") == (200, core.nothing())  # what fails here fails no turn
    service.config.values["recall"]["unverified_turns"] = "refuse"  # as a message from a host that does not say whose it is
    assert ask("/v1/compacted", session_id="s-1")[1]["context"] == ""
    assert ask("/v1/compacted", session_id="s-1", source="person")[1]["fact_ids"] == [umbrella]
    service.config.values["recall"].update(unverified_turns="recall", enabled=False)
    assert ask("/v1/compacted", session_id="s-1")[1]["context"] == ""
    service.close()


def test_the_hook_gives_it_to_the_new_context(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(client, "ensure", lambda data_dir, wait: {"url": "x"})  # what a session was given outlasts the service that gave it
    monkeypatch.setattr(client, "call", lambda service, method, path, body, agent, timeout: sent.append((path, agent, body)) or (200, {"context": "said again"}))
    for agent in ("codex", "zcode"):
        assert codex_hook.answer(EVENT, tmp_path, agent) == {"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": "said again"}}
        assert sent.pop() == ("/v1/compacted", agent, {"session_id": "s-1"})
    for event in ({**EVENT, "source": "startup"}, {**EVENT, "source": "resume"}, {**EVENT, "agent_id": "a-1"}, {**EVENT, "session_id": None}, {**EVENT, "session_id": "x" * 129}):
        assert codex_hook.answer(event, tmp_path, "codex") == {}
    assert codex_hook.answer({**EVENT, "agent_type": "explorer"}, tmp_path, "zcode") == {} and not sent
    monkeypatch.setattr(client, "call", lambda *a, **k: (404, {}))  # an older service
    assert codex_hook.answer(EVENT, tmp_path, "codex") == {}


def test_codex_and_zcode_run_the_hook_after_a_compaction_alone(tmp_path):
    data, home, config = tmp_path / "data", tmp_path / "codex", tmp_path / ".zcode" / "cli" / "config.json"
    home.mkdir()
    other = {"matcher": "startup", "hooks": [{"type": "command", "command": "their-own"}]}
    (home / "hooks.json").write_text(json.dumps({"hooks": {"SessionStart": [other]}}), encoding="utf-8")
    assert install.install_codex(data, home)["hook"]
    read = lambda: json.loads((home / "hooks.json").read_text(encoding="utf-8"))
    theirs, ours = read()["hooks"]["SessionStart"]
    assert theirs == other and ours == {"matcher": "compact", "hooks": [install.codex_hooks(data)["SessionStart"]]}
    hooks = read()
    hooks["hooks"]["SessionStart"][1]["matcher"] = ""  # it would run at every start
    (home / "hooks.json").write_text(json.dumps(hooks), encoding="utf-8")
    assert install.codex_hooks_lost(data, home) == ["SessionStart"] and install.install_codex(data, home)["hook"]
    assert read()["hooks"]["SessionStart"] == [theirs, ours]
    install.remove_codex(data, home)
    assert read()["hooks"]["SessionStart"] == [other]
    install.install_zcode(data, config)
    settings_ = json.loads(config.read_text(encoding="utf-8"))
    group, = settings_["hooks"]["events"]["SessionStart"]
    assert group["matcher"] == "compact" and group["hooks"] == settings_["hooks"]["events"]["Stop"][0]["hooks"]
    group["matcher"] = "*"
    config.write_text(json.dumps(settings_), encoding="utf-8")
    assert [p.split()[0] for p in install.zcode_hook_check(data, config)[1]] == ["SessionStart"]
