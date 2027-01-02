"""What an agent does in Antigravity, looked up while it works: its hooks as the processes it starts, a real service, and a
stand-in for the sidecar. Made-up facts in a temporary directory."""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from agents_memory_ledger import client, lifecycle
from agents_memory_ledger.engine.semantic import acting, chosen
from test_lifecycle import managed, semantic

SRC = Path(__file__).resolve().parents[2] / "src"
READS = "[recall]\nantigravity_reply = true\n"  # what a user writes who wants it
NAMING = "Tables in the shop database are named in the singular, with the prefix shop_."


@pytest.fixture(params=["instinct-2b-int8", "instinct-4b-int4"])
def shop(tmp_path, monkeypatch, request):
    """A service whose judge finds nothing for a message by itself, and the one fact there is behind what the agent does."""
    monkeypatch.setenv("PYTHONPATH", str(SRC))  # the service and the hooks import the package from here
    adapter = [adapter for profile, adapter in acting.BAR if profile == request.param][-1]
    for name, value in (("STRICT", "-9"), ("AFTER", "5"), ("DEVICE", "cuda"), ("ADAPTER", adapter), ("JUDGE_DELAY", "0.6")):
        monkeypatch.setenv(f"FAKE_SIDECAR_{name}", value)
    data = tmp_path / "data"
    managed(data, reranker=True)
    if request.param == chosen.PROFILE:
        settings = (data / "memory.toml").read_text(encoding="utf-8").replace("instinct-2b-int8", request.param)
        (data / "memory.toml").write_text(settings.replace('adapter = "models/adapter.safetensors"', 'wide_hs = "models/bge-m3"'), encoding="utf-8")
    settings = (data / "memory.toml").read_text(encoding="utf-8")
    (data / "memory.toml").write_text(READS + settings, encoding="utf-8")
    service = client.ensure(data)
    assert semantic(service, "ready")["judge_loaded"]
    added = client.call(service, "POST", "/v1/tools/call", {"tool": "fact_store", "args": {
        "action": "add", "title": "Table names", "content": NAMING, "origin": "said"}}, agent="t")[1]
    assert added["result"]["status"] == "added", added
    yield data
    client.stop(data)


def hook(data, **event) -> dict:
    """What Antigravity reads of one hook: the whole of its output."""
    given = {"conversationId": "c-1", "rootConversationId": "c-1", "workspacePaths": [str(data)], "cwd": str(data), "modelName": "gemini",
             "lastUserInput": "顺手把那张表也加了", **event}
    out = subprocess.run([sys.executable, "-m", "agents_memory_ledger.adapters.antigravity", "--agent", "antigravity", "--data-dir", str(data)],
                         input=json.dumps(given).encode(), capture_output=True, timeout=60)
    assert out.returncode == 0 and out.stderr == b"", out
    return json.loads(out.stdout)


def before_call(data, number, **event) -> str:
    """The words PreInvocation puts before the model: in the one shape Antigravity takes, without another field."""
    out = hook(data, hookEventName="PreInvocation", invocationNum=number, initialNumSteps=3, **event)
    if not out:
        return ""
    text = out["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert out == {"injectSteps": [{"systemMessage": {"systemMessage": text}}]}
    return text


def after_tool(data, name, args, **event) -> None:
    assert hook(data, hookEventName="PostToolUse", toolCall={"id": "toolu_01", "name": name, "args": args}, stepIdx=5, result="ok", error="", **event) == {}


def test_what_the_agent_does_brings_a_fact_to_the_next_model_call(shop):
    service = client.find(shop)
    assert service["acts"] and NAMING not in before_call(shop, 0)  # the message alone finds nothing
    after_tool(shop, "run_command", {"CommandLine": "git status --short", "WaitMsBeforeAsync": 5000})
    assert NAMING not in before_call(shop, 1)  # a look around is not looked up
    # several tools at once, as Antigravity runs them
    at_once = [("write_file", {"Path": "db/42.sql", "Content": "CREATE TABLE due_reminders (id bigserial)"}),
               ("run_command", {"CommandLine": "psql -f db/42.sql"}), ("edit_file", {"Path": "db/43.sql", "Target": "a", "Replacement": "b"})]
    tools = [threading.Thread(target=after_tool, args=(shop, *tool)) for tool in at_once]
    for tool in tools:
        tool.start()
    for tool in tools:
        tool.join(60)
    told = ""
    for number in range(2, 6):  # with a slow machine not before the one after
        told = told or before_call(shop, number)
    assert told.count(NAMING) == 1 and told.startswith("[Memory] These stored facts bear on the step you just took"), told
    assert before_call(shop, 6) == ""  # once
    log = (shop / lifecycle.LOG).read_text(encoding="utf-8")
    assert "recall while acting agent=antigravity count=1" in log and "CREATE TABLE" not in log


def test_a_step_that_no_model_call_followed_keeps_nothing_from_the_next_message(shop):
    before_call(shop, 0)
    after_tool(shop, "run_command", {"CommandLine": "psql -f db/42.sql"})
    time.sleep(1.5)  # read by now, and the person breaks in
    assert NAMING not in before_call(shop, 0, lastUserInput="先别动，把那张视图也改了")
    after_tool(shop, "run_command", {"CommandLine": "psql -f db/view.sql"})
    assert any(NAMING in before_call(shop, number) for number in (1, 2, 3))


def test_a_message_is_looked_up_behind_the_reply_in_the_conversation_s_record(shop):
    """Which the hook finds by the path that Antigravity names, in the directory it was installed into."""
    record = shop.parent / "gemini" / "antigravity" / "brain" / "c-1" / ".system_generated" / "logs" / "transcript.jsonl"
    record.parent.mkdir(parents=True)
    (shop / "agents.json").write_text(json.dumps({"antigravity": str(shop.parent / "gemini" / "config")}), encoding="utf-8")
    steps = [{"source": "USER_EXPLICIT", "type": "USER_INPUT", "status": "DONE", "content": "<USER_REQUEST>提醒表怎么建？</USER_REQUEST>"},
             {"source": "MODEL", "type": "PLANNER_RESPONSE", "status": "DONE", "tool_calls": [{"name": "run_command", "args": {}}]},
             {"source": "MODEL", "type": "GENERIC", "status": "DONE", "content": "Exit code 0"},
             {"source": "MODEL", "type": "PLANNER_RESPONSE", "status": "DONE", "content": "两种建法，你选哪个？"}]
    record.write_text("".join(json.dumps(step) + "\n" for step in steps[:3]), encoding="utf-8")
    told = {"transcriptPath": str(record), "lastUserInput": "第二个吧，就按那样建"}
    assert NAMING not in before_call(shop, 0, **told)  # broken off: there is no reply
    record.write_text("".join(json.dumps(step) + "\n" for step in steps), encoding="utf-8")
    assert NAMING not in before_call(shop, 0, **told, conversationId="c-2")  # not that conversation's
    assert NAMING in before_call(shop, 0, **{**told, "lastUserInput": "第二个吧，就照你说的建"})
    kept = [shop / lifecycle.LOG, *(path for path in shop.glob("memory_store.db*") if not path.name.endswith("-shm"))]
    assert len(kept) > 1 and b"recall id=" in kept[0].read_bytes() and not any("两种建法".encode() in path.read_bytes() for path in kept)


def test_no_record_is_opened_before_the_user_says_so(shop):
    assert client.find(shop)["transcript"] is True
    client.stop(shop)
    settings = (shop / "memory.toml").read_text(encoding="utf-8")
    (shop / "memory.toml").write_text(settings.replace(READS, ""), encoding="utf-8")
    service = client.ensure(shop)
    assert service["transcript"] is False and service["acts"] and service["later"]
