"""What the agent said last, from the end of its turn (the hosts' Stop hook) to the next message's lookup."""
import io
import json
import sys
import time
from types import SimpleNamespace

import pytest

from agents_memory_ledger import client, turn_recall
from agents_memory_ledger import config as settings
from agents_memory_ledger.adapters import codex_hook
from agents_memory_ledger.core import nothing
from agents_memory_ledger.service import Service

REPLY = "Two places could hold it: the attic, or the cedar box in the hall. Which one should I check first?"
STOP = {"hook_event_name": "Stop", "session_id": "s-1", "turn_id": "t-1", "last_assistant_message": REPLY}


def test_a_reply_waits_for_one_message_and_a_new_one_takes_its_place():
    held = turn_recall.Replies()
    assert not held.hold(("codex", "a"), "", wanted=2) and held.take(("codex", "a")) == ("", 2)
    held.hold(("codex", "a"), "old")
    held.hold(("codex", "a"), "new")
    held.hold(("codex", "b"), "b's")
    take = lambda agent, session: held.take((agent, session))[0]
    assert take("codex", "a") == "new" and take("codex", "a") == "" and take("zcode", "b") == ""
    held.hold(("codex", "b"), "")
    assert take("codex", "b") == ""  # a turn that ended without one: the older is not what is answered
    for n in range(held.SESSIONS + 1):
        held.hold(("codex", str(n)), "said")
    assert take("codex", "0") == "" and take("codex", "1") == "said"
    for n in range(held.SESSIONS):  # messages of sessions that hold none, their turns to be known by
        held.take(("zcode", str(n)), f"t-{n}")
    assert take("codex", "2") == "said" and len(held._held) <= held.SESSIONS and len(held._turns) == held.SESSIONS
    held.take(("codex", "at work"), "t-1"), held.take(("codex", "at work"), "t-2")
    for n in range(held.SESSIONS):  # nor do sessions that ended take from one at work what its turns were
        held.hold(("dsh", str(n)), "said")
    assert not held.hold(("codex", "at work"), "late", "t-1")


@pytest.fixture
def asked(tmp_path, monkeypatch):
    """A service whose lookups are only written down: ask(path, **body), and what each was looked up with."""
    service, seen = Service(settings.load(tmp_path / "data", {}), "t"), []
    monkeypatch.setattr(service.memory, "recall", lambda prompt, **k: seen.append((prompt, k["before"])) or nothing())
    headers = {"X-Agent-Instance": "i", "Authorization": "Bearer t"}

    def ask(path, agent="codex", **body):
        status, answer = service.handle("POST", path, {**headers, "X-Agent-Id": agent}, json.dumps(body).encode())
        assert status == 200, answer
        return answer
    yield SimpleNamespace(ask=ask, seen=seen, service=service)
    service.close()


def test_the_next_message_of_the_session_is_looked_up_with_it_once(asked):
    message = {"prompt": "the second one then", "session_id": "s-1"}
    assert asked.ask("/v1/replied", session_id="s-1", reply=REPLY) == {"held": True}
    asked.ask("/v1/recall", **{**message, "session_id": "s-2"})
    asked.ask("/v1/recall", agent="zcode", **message)
    asked.ask("/v1/recall", **message, source="background")  # a subagent's task, a notice: not the answer to it
    asked.ask("/v1/recall", **message, source="explicit")
    assert [before for _, before in asked.seen] == [""] * 4
    asked.ask("/v1/recall", **message)
    asked.ask("/v1/recall", **message)
    assert [before for _, before in asked.seen[4:]] == [REPLY, ""]
    asked.ask("/v1/replied", session_id="s-1", reply=REPLY)
    asked.ask("/v1/recall", **message, before="What the host itself says.")
    assert asked.seen[-1][1] == "What the host itself says."


def test_a_message_that_asks_for_nothing_uses_the_reply_up_too(asked):
    """"ok", and then the turn is broken off: no newer reply comes, and the next message does not answer this one."""
    asked.ask("/v1/replied", session_id="s-1", reply=REPLY)
    asked.ask("/v1/recall", prompt="ok", session_id="s-1")
    asked.ask("/v1/recall", prompt="stop, write the summary of the meeting instead", session_id="s-1")
    assert asked.seen[-1][1] == ""
    asked.ask("/v1/replied", session_id="s-1", reply=REPLY)
    asked.ask("/v1/recall", prompt="the second one then", session_id="s-1", before="What the host itself says.")
    asked.ask("/v1/recall", prompt="and what about the third one", session_id="s-1")
    assert asked.seen[-1][1] == ""


def test_a_reply_is_held_short_and_never_with_a_credential(asked):
    long = "The start. " + "word " * 5000 + "The end?"
    asked.ask("/v1/replied", session_id="s-1", reply=long)
    asked.ask("/v1/recall", prompt="yes, go on with that", session_id="s-1")
    held = asked.seen[-1][1]
    assert held.startswith("The start.") and held.endswith("The end?") and len(held) < 420
    asked.ask("/v1/replied", session_id="s-1", reply=REPLY)
    secret = "The key is sk-" + "a1B2c3D4" * 5 + ". " + "word " * 400 + "Shall I use it?"  # past what would be kept
    assert asked.ask("/v1/replied", session_id="s-1", reply=secret) == {"held": False}
    asked.ask("/v1/recall", prompt="yes, use that one", session_id="s-1")
    assert asked.seen[-1][1] == ""
    asked.ask("/v1/replied", session_id="s-1", reply=secret)
    held = asked.service.replies.take(("codex", "s-1"))
    assert held == ("", 2)  # nothing of it, but that the next message may be the one it asked for in its place
    asked.ask("/v1/replied", session_id="s-1", reply=secret.replace("Shall I use it?", "It is refused. What is the new password?"))
    assert asked.service.replies.take(("codex", "s-1")) == ("", 3)
    middle = "The start. " + "word " * 200 + "I also need the admin password of the router. " + "word " * 200 + "Anything else?"
    wrapped = "<system-reminder>The build is done, and nothing failed. Go on where you were.</system-reminder>\nhunter2"
    for said, kept in (("hunter2", False), (wrapped, False), ("no, go on with the backup now", True)):  # the question is not in what is kept
        assert asked.ask("/v1/replied", session_id="s-1", reply=middle) == {"held": True}
        asked.ask("/v1/recall", prompt=said, session_id="s-1")
        assert bool(asked.seen[-1][1]) is kept


@pytest.mark.parametrize("reply, message, used", [
    ("- The token counter moved to utils.py\n- The tests pass\nWhich file should I look at next?", "schema.sql", True),
    ("The token check moved too. Shall I add the table while I am at it?", "yes", True), ("- The build is done\nWhat is the admin password?", "correcthorse", False),
    ("还缺 GitHub token。", "3f9a1c7e5b2d4806" * 2, False)])
def test_a_message_is_judged_by_the_whole_reply_and_not_by_the_line_that_is_kept(tmp_path, monkeypatch, reply, message, used):
    service, seen = Service(settings.load(tmp_path / "data", {}), "t"), []
    prefetch = service.memory.provider.prefetch
    monkeypatch.setattr(service.memory.provider, "prefetch", lambda query, **k: seen.append(k["before"]) or prefetch(query, **k))
    headers = {"X-Agent-Id": "zcode", "X-Agent-Instance": "i", "Authorization": "Bearer t"}
    ask = lambda path, **body: service.handle("POST", path, headers, json.dumps({"session_id": "s-1", **body}).encode())[1]
    ask("/v1/replied", reply=reply), ask("/v1/recall", prompt=message, prefiltered=True)
    assert [bool(before) for before in seen] == [used]
    ask("/v1/recall", prompt=message, prefiltered=True, before=reply)  # and where the host itself has it
    assert [bool(before) for before in seen] == [used] * 2
    service.close()


def test_a_reply_that_comes_when_the_next_turn_has_begun_is_not_the_last(tmp_path):
    service = Service(settings.load(tmp_path / "data", {}), "t")
    headers = {"X-Agent-Id": "codex", "X-Agent-Instance": "i", "Authorization": "Bearer t"}
    ask = lambda path, **body: service.handle("POST", path, headers, json.dumps({"session_id": "s-1", **body}).encode())[1]
    assert ask("/v1/replied", reply=REPLY, turn_id="t-0")["held"]  # of a session not known yet
    for turn in ("t-1", "t-2"):
        ask("/v1/recall", prompt=f"move the photos to the small disk, part {turn}", turn_id=turn)
    assert not ask("/v1/replied", reply=REPLY, turn_id="t-1")["held"] and service.replies.take(("codex", "s-1"))[0] == ""
    assert ask("/v1/replied", reply=REPLY, turn_id="t-2")["held"] and ask("/v1/replied", reply=REPLY)["held"]
    service.config.values["recall"]["unverified_turns"] = "refuse"  # no message of these hosts would take it
    assert not ask("/v1/replied", reply=REPLY, turn_id="t-2")["held"] and service.replies.take(("codex", "s-1"))[0] == ""
    service.close()


def test_the_end_of_a_turn_that_no_message_opened_is_the_last(asked):
    """Codex goes on by itself with a goal, or for another agent's mail: a new turn_id, and no message with it."""
    ask = lambda path, **body: asked.ask(path, session_id="s-1", **body)
    ask("/v1/recall", prompt="find out where the box could go", turn_id="t-1")
    assert ask("/v1/replied", reply=REPLY, turn_id="t-1")["held"]
    assert ask("/v1/replied", reply="Both are finished. Option one, or two?", turn_id="t-2")["held"]
    ask("/v1/recall", prompt="the second one then", turn_id="t-3")
    assert asked.seen[-1][1] == "Both are finished. Option one, or two?"
    assert ask("/v1/replied", reply=REPLY, turn_id="t-4")["held"]  # with none held before it
    ask("/v1/recall", prompt="the first of them", turn_id="t-5")
    ask("/v1/recall", prompt="and be quick", turn_id="t-5")  # said while that turn ran
    assert [before for _, before in asked.seen[-2:]] == [REPLY, ""]
    assert not ask("/v1/replied", reply=REPLY, turn_id="t-3")["held"] and ask("/v1/replied", reply=REPLY, turn_id="t-5")["held"]
    ask("/v1/recall", prompt="once more, please", turn_id="t-3")  # a turn known before goes on: it is the latest again
    assert ask("/v1/replied", reply=REPLY, turn_id="t-3")["held"] and not ask("/v1/replied", reply=REPLY, turn_id="t-5")["held"]


def test_a_message_that_comes_while_the_reply_is_screened_leaves_it_behind(asked, monkeypatch):
    message = {"prompt": "write the summary instead", "session_id": "s-1"}
    asked.ask("/v1/recall", **message, turn_id="t-1")
    monkeypatch.setattr(asked.service.memory, "reply_kept", lambda reply: asked.ask("/v1/recall", **message, turn_id="t-2") and reply)
    assert asked.ask("/v1/replied", session_id="s-1", reply=REPLY, turn_id="t-1") == {"held": False}
    asked.ask("/v1/recall", **message, turn_id="t-3")
    assert asked.seen[-1][1] == ""


def test_what_a_session_said_is_forgotten_after_a_day(asked):
    asked.ask("/v1/recall", prompt="find out where the box could go", session_id="s-1", turn_id="t-1")
    asked.ask("/v1/replied", session_id="s-1", reply=REPLY)
    asked.service.late.hold(("codex", "s-1"), ["the second one, please", REPLY, {}])
    now = time.monotonic()
    asked.service.tick(now + turn_recall.LASTS - 60)
    assert asked.service.replies._held and asked.service.replies._turns and asked.service.late._held
    asked.service.tick(now + turn_recall.LASTS + 60)
    assert not asked.service.replies._held and not asked.service.replies._turns and not asked.service.late._held


def test_a_message_too_long_to_send_is_looked_up_by_its_ends(tmp_path, monkeypatch):
    """Refused whole, it left the older reply to be read with the message after it."""
    bodies = []
    monkeypatch.setattr(turn_recall, "ask", lambda data_dir, body, agent, seconds: bodies.append(body) or {})

    def sent(prompt):
        codex_hook.answer({"hook_event_name": "UserPromptSubmit", "session_id": "s-1", "turn_id": "t-1", "prompt": prompt}, tmp_path, "codex")
        assert len(json.dumps(bodies[-1])) < 1 << 20 and len(bodies[-1]["prompt"]) <= 1 << 19
        return bodies[-1]["prompt"]
    for letter in ("中", "\N{GRINNING FACE}", "x"):  # six bytes on the way, twelve, one
        long = sent("开头\n" + letter * 600_000 + "\n结尾")
        assert long.startswith("开头") and long.endswith("结尾") and letter * 30_000 in long
    for whole in ("the second one then", "word\n" * 100_000, "中" * 160_000):  # what the service takes goes as it is
        assert sent(whole) == whole
    assert bodies[-1]["turn_id"] == "t-1"
    # a tag of the host's that the cut would part from the one that closes it: the question behind it stays, its text does not
    wrapped = "Look at this.\n<system-reminder>" + "host text\n" * 90_000 + "</system-reminder>\n"
    assert sent(wrapped + "So where is the box?") == "Look at this.\n\nSo where is the box?"
    secret, seen = "password: hunter2correct", set()
    for at in range(0, 60, 3):  # a credential that the cut goes through: all of it, which the service knows for one, or nothing
        half = (1 << 18) - at
        for long in (sent("x" * half + f"\n{secret}\n" + "y" * 300_000), sent("x" * 300_000 + f"\n{secret}\n" + "y" * half)):
            seen.add(secret in long)
            assert secret in long or not [part for part in ("hunter2", "correct", "sword:") if part in long]
    assert seen == {True, False}


def test_nothing_is_held_with_recall_off(tmp_path):
    service = Service(settings.load(tmp_path / "data", {}), "t")
    service.config.values["recall"]["enabled"] = False
    body = json.dumps({"session_id": "s-1", "reply": REPLY}).encode()
    assert service.handle("POST", "/v1/replied", {"X-Agent-Id": "codex", "Authorization": "Bearer t"}, body) == (200, {"held": False})
    service.close()


@pytest.fixture
def sent(monkeypatch):
    out = []
    monkeypatch.setattr(client, "find", lambda data_dir: {"url": "x"})
    monkeypatch.setattr(client, "call", lambda service, method, path, body, agent, timeout: out.append((path, agent, body)) or (404, {}))
    return out


def test_the_hook_passes_on_a_persons_turn_and_says_nothing_to_the_host(sent, tmp_path, monkeypatch):
    for agent in ("codex", "zcode"):  # 404: an older service, which goes on without it
        assert codex_hook.answer(STOP, tmp_path, agent) == {}
    assert sent == [("/v1/replied", agent, {"session_id": "s-1", "reply": REPLY, "turn_id": "t-1"}) for agent in ("codex", "zcode")]
    for reply in (None, 7, "x" * (codex_hook._MOST_REPLY + 1)):  # none, or too long to be screened: the older one goes
        codex_hook.answer({**STOP, "last_assistant_message": reply}, tmp_path, "codex")
        assert sent.pop()[2] == {"session_id": "s-1", "reply": "", "turn_id": "t-1"}
    for event in ({**STOP, "agent_id": "agent-7"}, {**STOP, "session_id": None}, {**STOP, "session_id": "x" * 129}):
        assert codex_hook.answer(event, tmp_path, "codex") == {}
    codex_hook.answer({**STOP, "turn_id": None}, tmp_path, "zcode")  # a host that names no turn
    assert sent.pop()[2] == {"session_id": "s-1", "reply": REPLY}
    monkeypatch.setattr(client, "find", lambda data_dir: None)  # no service: none is started for this
    assert codex_hook.answer(STOP, tmp_path, "codex") == {} and len(sent) == 2


@pytest.mark.parametrize("fails", [False, True])
def test_a_stop_hook_answers_in_json_whatever_happens(sent, tmp_path, monkeypatch, capsys, fails):
    """Codex takes plain text from a Stop hook for a mistake."""
    if fails:
        monkeypatch.setattr(client, "call", lambda *a, **k: (_ for _ in ()).throw(OSError()))
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(json.dumps(STOP).encode())))
    monkeypatch.setattr(sys, "argv", ["codex_hook", "--agent", "codex", "--data-dir", str(tmp_path)])
    codex_hook.main()
    told = capsys.readouterr()
    assert told.out == "{}" and ("not passed on (OSError)" in told.err) is fails
