"""What Antigravity's hook hands in as the reply that a message answers, from the conversation's own record. The records here
are made up, in the form its 2026 versions write; no real one is read."""
import json
import os
import random

import pytest

from agents_memory_ledger import client, turn_recall
from agents_memory_ledger import config as settings
from agents_memory_ledger.adapters import antigravity
from agents_memory_ledger.service import Service

ASKED, CLOSING = "第二个吧，就按你说的改", "两种都行：直接改表，或者另建一张。选哪个？"  # twenty characters or so
CHAT = "0b6d1c52-made-up"


def step(source, kind, content=None, status="DONE", **more) -> dict:
    return {"source": source, "type": kind, "status": status, "created_at": "2027-01-02T10:00:00Z",
            **({} if content is None else {"content": content}), **more}


def user(text, **more) -> dict:
    return step("USER_EXPLICIT", "USER_INPUT", f"<USER_REQUEST>\n{text}\n</USER_REQUEST>\n<ADDITIONAL_METADATA>\nThe time is now.\n</ADDITIONAL_METADATA>", **more)


def says(text, **more) -> dict:
    return step("MODEL", "PLANNER_RESPONSE", text, thinking="not for anybody", **more)


def works(text=None) -> dict:
    return step("MODEL", "PLANNER_RESPONSE", text, tool_calls=[{"name": "run_command", "args": {"CommandLine": "\"make\""}}])


def tool(text="Exit code 0", status="DONE") -> dict:
    return step("MODEL", "GENERIC", text, status)


@pytest.fixture
def chat(tmp_path, monkeypatch):
    """Antigravity's directories and a service that wants the reply: chat.hands(steps) is what the recall for ASKED then says."""
    data = tmp_path / "data"
    data.mkdir()
    (data / "agents.json").write_text(json.dumps({"antigravity": str(tmp_path / "gemini" / "config")}), encoding="utf-8")
    sent, service = [], {"token": "t", "transcript": True}
    monkeypatch.setattr(turn_recall.client, "ensure", lambda data_dir, wait: service)
    monkeypatch.setattr(turn_recall.client, "call", lambda service, method, path, body, agent, timeout: sent.append(body) or (200, {"context": ""}))

    class Chat:
        path = tmp_path / "gemini" / "antigravity" / "brain" / CHAT / ".system_generated" / "logs" / "transcript.jsonl"
        wanted = service

        @staticmethod
        def write(steps, path=None, end="\n"):
            path = path or Chat.path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("\n".join(one if isinstance(one, str) else json.dumps({"step_index": n, **one}, ensure_ascii=n % 2 == 0)
                                      for n, one in enumerate(steps)) + end, encoding="utf-8", newline="\n")

        @staticmethod
        def hands(steps=None, asked=ASKED, **event):
            if steps is not None:
                Chat.write(steps)
            event = {"transcriptPath": str(Chat.path), "conversationId": CHAT, "rootConversationId": CHAT, "lastUserInput": asked, "invocationNum": 0, **event}
            antigravity.answer(event, data, "antigravity")
            body = sent.pop()
            assert ("before" in body) is not (body.get("unheard") is True) and body["session_id"] == event["conversationId"]
            return body.get("before")
    return Chat


BEFORE = [user("给订单表加一列"), works("我先看看表。"), tool(), says(CLOSING)]


def test_a_short_closing_line_is_the_reply_whether_or_not_the_message_is_in_the_record_yet(chat):
    assert chat.hands(BEFORE) == CLOSING == chat.hands([*BEFORE, user(ASKED)])
    assert chat.hands([*BEFORE, user(ASKED), step("SYSTEM", "CHECKPOINT", "A summary of what was said before.")]) == CLOSING
    far = [user("更早的一条"), says("更早的一句"), user("给订单表加一列"), *[x for n in range(400) for x in (works(), tool(f"USER_INPUT PLANNER_RESPONSE {n}" * 9))], says(CLOSING)]
    assert chat.hands([*far, user(ASKED)]) == CLOSING
    noise = [step("SYSTEM", "SYSTEM_MESSAGE", "Task id \"7\" finished"), step("SYSTEM_SDK", "SYSTEM_MESSAGE", "x"), tool("half", "RUNNING"), tool("no", "ERROR")]
    assert chat.hands([*BEFORE, *noise, user(ASKED)]) == CLOSING


def test_a_turn_that_was_broken_off_has_no_reply_and_an_older_one_is_not_taken_for_it(chat):
    older = [*BEFORE, user("先别动，看看索引")]
    for last in ([works("我来看索引。")], [works("我来看索引。"), tool("half", "RUNNING")], [works()], [], [says("写到一半", status="RUNNING")], [says("  ")]):
        assert chat.hands([*older, *last]) is None and chat.hands([*older, *last, user(ASKED)]) is None
    assert chat.hands([user(ASKED)]) is None and chat.hands([]) is None  # the first message of a conversation
    assert chat.hands([*BEFORE, user(ASKED), works("我来改。"), tool()]) == CLOSING  # a background task's end: the same message


def test_what_the_record_cuts_is_taken_as_it_is(chat):
    reply, message = "很长的回答。" * 600, "把下面这段日志看一遍 " + "line of a log " * 500
    cut = says(reply[:2000] + "\n<truncated>\n", truncated_fields=["content"])
    assert chat.hands([user("x"), cut, user(ASKED)]).startswith("很长的回答。")
    held = {**user(message), "truncated_fields": ["content"]}
    held["content"] = held["content"][:2000]
    assert chat.hands([*BEFORE, held], message) == CLOSING and chat.hands([*BEFORE, held], ASKED) is None
    assert chat.hands([user("x"), says("a" * 20_001), user(ASKED)]) is None  # as of the other hosts
    long = "长" * (150_000 - len(CLOSING))  # with the message it has to go into a megabyte
    assert chat.hands(BEFORE, long) == CLOSING and chat.hands(BEFORE, long + "长") is None


def test_it_reads_from_the_end_and_no_further_than_it_has_to(chat, monkeypatch):
    steps = [user("长的一条"), *[tool("输出 " * 50) for _ in range(300)], says(CLOSING), user(ASKED)]
    assert chat.hands(steps) == CLOSING
    size = chat.path.stat().st_size
    monkeypatch.setattr(antigravity, "_FAR", 300)
    assert size > 300 and chat.hands() is None  # further back than it reads
    monkeypatch.setattr(antigravity, "_FAR", 2000)
    assert chat.hands() == CLOSING
    r, want = random.Random(1), [json.loads(line) for line in chat.path.read_text(encoding="utf-8").splitlines()]
    for block in (1, 7, 64, 1000, size - 1, size, size + 1, r.randint(2, size)):
        monkeypatch.setattr(antigravity, "_BLOCK", block)
        monkeypatch.setattr(antigravity, "_FAR", 10**9 if block > 60 else 3000)
        assert [s["type"] for s in antigravity._backwards(chat.path)] == ["USER_INPUT", "PLANNER_RESPONSE", *(["USER_INPUT"] if block > 60 else [])]
    assert [s for s in want if s["type"] != "GENERIC"][::-1] == [*antigravity._backwards(chat.path)]


def test_what_cannot_be_read_is_passed_over(chat):
    half = json.dumps(says("还没写完的一"), ensure_ascii=False)[:60]
    chat.write([*BEFORE, half], end="")
    assert chat.hands() == CLOSING
    odd = ["", "[1, \"USER_INPUT\"]", "\"PLANNER_RESPONSE\"", "{\"type\": \"USER_INPUT\"" + "[" * 9000, "not json PLANNER_RESPONSE",
           {"type": "PLANNER_RESPONSE", "source": "MODEL", "status": "DONE", "content": ["a"]}, {"type": ["USER_INPUT"]}]
    assert chat.hands([*BEFORE, *odd]) == CLOSING
    chat.path.write_bytes(b"\xff\xfe PLANNER_RESPONSE\n" * 9)
    assert chat.hands() is None
    chat.path.unlink()
    assert chat.hands() is None


def test_no_other_file_is_opened(chat, tmp_path, monkeypatch):
    """Only the record of this conversation, where Antigravity keeps it, and by the name the event gives."""
    chat.write([*BEFORE])
    other = chat.path.parents[2].with_name("another") / ".system_generated" / "logs" / "transcript.jsonl"
    outside, full = tmp_path / CHAT / ".system_generated" / "logs" / "transcript.jsonl", chat.path.with_name("transcript_full.jsonl")
    for path in (other, outside, full):
        chat.write([*BEFORE], path)
    opened, read = [], antigravity._said_before
    monkeypatch.setattr(antigravity, "_said_before", lambda path, asked: opened.append(path) or read(path, asked))
    for given in (str(other), str(outside), str(full), "", None, 7, "transcript.jsonl", "//server/share/transcript.jsonl"):
        assert chat.hands(transcriptPath=given) is None, given
    assert chat.hands(conversationId="..") is None and chat.hands(conversationId="another") is None
    assert chat.hands(rootConversationId="its-parent") is None and opened == []  # a subagent's
    assert chat.hands() == CLOSING and [path.resolve() for path in opened] == [chat.path.resolve()]
    for app in ("antigravity-cli", "antigravity-ide"):
        path = tmp_path / "gemini" / app / "brain" / CHAT / ".system_generated" / "logs" / "transcript.jsonl"
        chat.write([user("x"), says(app)], path)
        assert chat.hands(transcriptPath=str(path)) == app


def test_a_conversation_is_known_by_a_name_and_not_by_a_path(chat, tmp_path):
    elsewhere = tmp_path / "x"
    path = elsewhere / ".system_generated" / "logs" / "transcript.jsonl"
    chat.write(BEFORE, path), chat.write(BEFORE)
    data, record = tmp_path / "data", lambda name, given: antigravity._record({"transcriptPath": str(given)}, name, data)
    assert record(CHAT, chat.path) == chat.path.resolve()
    up = os.path.relpath(elsewhere, chat.path.parents[3])
    for name in (str(elsewhere), elsewhere.as_posix(), up, "..", ".", "", CHAT + "/", CHAT + "\n"):
        assert record(name, path) is record(name, chat.path) is None, name


def link(at, to):
    try:
        at.symlink_to(to, target_is_directory=to.is_dir())
    except OSError:  # Windows lets only some users make one; a junction, which is for directories, any
        if os.name != "nt" or not to.is_dir():
            pytest.skip("no link to a file can be made here")
        import _winapi
        _winapi.CreateJunction(str(to), str(at))


def test_a_link_to_a_file_elsewhere_is_not_followed(chat, tmp_path):
    """Under the directory that holds the records; that one may be a link of the user's."""
    chat.write(BEFORE)
    elsewhere, brain = tmp_path / "elsewhere", chat.path.parents[3]
    brain.rename(elsewhere)
    link(brain, elsewhere)
    assert chat.hands() == CLOSING == chat.hands(transcriptPath=str(elsewhere / chat.path.relative_to(brain)))
    brain.unlink(), brain.mkdir()
    link(brain / CHAT, elsewhere / CHAT)
    assert chat.path.is_file() and chat.hands() is None  # the whole conversation is another's
    (brain / CHAT).unlink()
    chat.path.parent.mkdir(parents=True)
    link(chat.path, elsewhere / CHAT / chat.path.relative_to(brain / CHAT))
    assert chat.path.is_file() and chat.hands() is None


def test_what_is_no_file_is_not_opened_and_no_error_loses_the_recall(chat, tmp_path, monkeypatch):
    chat.path.mkdir(parents=True)
    assert chat.hands() is None  # a directory
    chat.path.rmdir()
    if hasattr(os, "mkfifo"):  # a pipe that nobody writes to would hold the hook up
        os.mkfifo(chat.path)
        assert antigravity._record({"transcriptPath": str(chat.path)}, CHAT, tmp_path / "data") is None and chat.hands() is None
        chat.path.unlink()
        loop = chat.path.parents[3] / "loop"
        loop.symlink_to("loop")  # Path.resolve raises RuntimeError for it in Python 3.11 and 3.12
        assert chat.hands(conversationId="loop", rootConversationId="loop", transcriptPath=str(loop.joinpath(*antigravity._RECORD))) is None
    chat.write(BEFORE)
    for error in (RuntimeError, OSError, RecursionError):
        monkeypatch.setattr(antigravity, "_said_before", lambda *a, error=error: (_ for _ in ()).throw(error("no")))
        assert chat.hands() is None


def test_nothing_is_read_unless_the_service_says_so(chat, monkeypatch):
    chat.write(BEFORE)
    looked, record = [], antigravity._record
    monkeypatch.setattr(antigravity, "_record", lambda *a: looked.append(a) or record(*a))
    for said in (False, None):
        chat.wanted["transcript"] = said
        assert chat.hands() is None and looked == []
    chat.wanted["transcript"] = True
    assert chat.hands() == CLOSING and len(looked) == 1


def test_the_switch_is_what_the_service_says(tmp_path, monkeypatch):
    def health(line):
        (tmp_path / settings.FILE).write_text(f"[recall]\n{line}\n", encoding="utf-8")
        service = Service.__new__(Service)
        service.config = settings.load(tmp_path, {})
        service.started, service.clients = 0, {}
        service.stopping = type("E", (), {"is_set": lambda self: False})()
        service.memory = type("M", (), {"hears_acts": lambda self: True})()
        service._status = lambda: {}
        return service._health({})

    on = "antigravity_reply = true\n"
    assert health("")["transcript"] is False and health(on)["transcript"] is True  # off until the user sets it
    assert [health(line)["transcript"] for line in ("antigravity_reply = false", on + "enabled = false", on + 'unverified_turns = "refuse"')] == [False] * 3
    assert health("")["later"] is True
    (tmp_path / "service.json").write_text(json.dumps({"url": "x", "token_file": str(tmp_path / "token")}), encoding="utf-8")
    (tmp_path / "token").write_text("t", encoding="ascii")
    for name in ("transcript", "later"):
        for said, wanted in (({name: True}, True), ({}, False), ({name: 1}, False)):  # an older service says nothing
            monkeypatch.setattr(client, "call", lambda *a, said=said, **k: (200, said))
            assert client.find(tmp_path)[name] is wanted
