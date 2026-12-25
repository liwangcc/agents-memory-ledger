"""A change that an agent's client cannot put to the person, answered by them in a terminal. Synthetic facts, a real service."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents_memory_ledger import approve, client
from agents_memory_ledger.__main__ import main
from agents_memory_ledger.adapters import mcp as adapter

UMBRELLA = "The red umbrella hangs in the hallway"
SRC = Path(__file__).resolve().parents[2] / "src"


@pytest.fixture
def antigravity(tmp_path, monkeypatch):
    """What Antigravity's MCP server does with a call, on a system without a dialog: (the call, the data directory)."""
    monkeypatch.setenv("PYTHONPATH", str(SRC))
    monkeypatch.setattr(adapter, "DIALOG", False)
    data = tmp_path / "data"
    session = client.Session(data, "antigravity")
    bridge = adapter.Bridge(session)
    context = SimpleNamespace(session=SimpleNamespace(client_capabilities=None), protocol_version="2025-06-18", request_id=1)

    def call(**args):
        done = asyncio.run(bridge.call_tool(context, SimpleNamespace(name="fact_store", arguments=args, meta=None, request_state=None)))
        return json.loads(done.content[0].text)
    yield call, data
    session.close()
    client.stop(data)


def at_a_terminal(monkeypatch, *answers):
    said = iter(answers)
    monkeypatch.setattr(approve.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(approve.sys.stdout, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda question: next(said))


def test_a_change_waits_for_the_person_and_runs_on_their_yes(antigravity, monkeypatch, capsys):
    call, data = antigravity
    fact = call(action="add", title="Red umbrella", content=UMBRELLA, origin="said")["fact_id"]
    text = lambda: call(action="get", fact_ids=[fact])["facts"][0]
    moved = {"action": "change", "fact_id": fact, "content": "The red umbrella is in the shed", "expect": json.dumps({fact: text()["rev"]})}

    asked = call(**moved)
    assert asked["status"] == "waiting_for_user" and approve.command(data) in asked["message"]
    assert "Never run it for them" in asked["message"] and text()["content"] == UMBRELLA
    first, = client.call(client.find(data), "GET", "/v1/approvals/left")[1]["waiting"]
    assert call(**moved)["status"] == "waiting_for_user"  # sent again all the same: one question, which they may be reading
    assert [one["id"] for one in client.call(client.find(data), "GET", "/v1/approvals/left")[1]["waiting"]] == [first["id"]]
    with monkeypatch.context() as patch:
        at_a_terminal(patch, "n")
        assert approve.ask(data) == {"waiting": 0, "answered": [{"approved": False}]}
        said = capsys.readouterr().out
        assert "1 of 1, from antigravity" in said and "in the shed" in said and UMBRELLA in said
        assert text()["content"] == UMBRELLA
        assert approve.ask(data)["waiting"] == 0 and "Nothing is waiting" in capsys.readouterr().out

    call(**moved)
    with monkeypatch.context() as patch:
        at_a_terminal(patch, "y")
        assert approve.ask(data)["answered"] == [{"approved": True}]
    assert text()["content"] == "The red umbrella is in the shed"

    call(action="forget", fact_id=fact, expect=json.dumps({fact: text()["rev"]}))  # the fact changes before the answer
    service, codex = client.find(data), {"agent": "codex", "instance": "codex-1"}
    change = {"tool": "fact_store", "session_id": "s", "args": {"action": "change", "fact_id": fact, "content": "It is in the car",
                                                               "expect": {str(fact): text()["rev"]}}}
    token = client.call(service, "POST", "/v1/approvals/preview", change, **codex)[1]["approval_token"]
    assert client.call(service, "POST", "/v1/approvals/leave", {"approval_token": token}, agent="hermes", instance="hermes-1")[0] == 409
    assert client.call(service, "POST", "/v1/approvals/execute", {"approval_token": token}, **codex)[0] == 200
    with monkeypatch.context() as patch:
        at_a_terminal(patch, "y")
        answered, = approve.ask(data)["answered"]
    assert answered["approved"] and answered["error"] and text()["content"] == "It is in the car"


def test_only_a_terminal_answers(antigravity, monkeypatch, capsys):
    _, data = antigravity
    monkeypatch.setattr(approve.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    assert main(["approve", "--data-dir", str(data)]) == 1 and "an agent must not" in capsys.readouterr().err


def test_what_a_fact_says_cannot_steer_the_terminal():
    assert approve._plain("a\x1b[2K\rb\u202e c\n伞") == "a[2Kb c\n伞"


def test_the_service_waits_for_the_answer_when_the_agent_is_closed(tmp_path):
    from agents_memory_ledger import config, service

    api = service.Service(config.load(tmp_path))
    try:
        api._active -= 10_000
        assert api.tick()
        api.approvals["t"] = {"left": "a", "until": api._active + 20_000}
        assert not api.tick()
        api.approvals["t"]["until"] = 0
        assert api.tick() and not api.approvals
    finally:
        api.close()


def test_the_command_works_in_a_shell_that_knows_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(approve.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(approve.settings, "default_data_dir", lambda: tmp_path)
    monkeypatch.delenv("AGENTS_MEMORY_LEDGER_DIR", raising=False)
    assert approve.command(tmp_path).endswith(" approve") and approve.command(tmp_path / "a b").endswith("a b'")
    (tmp_path / ".local/bin").mkdir(parents=True)
    (tmp_path / ".local/bin/agents-memory-ledger").touch()
    assert approve.command(tmp_path) == "~/.local/bin/agents-memory-ledger approve"
    monkeypatch.setenv("AGENTS_MEMORY_LEDGER_DIR", str(tmp_path))  # the agent's own, which their shell may not have
    assert "--data-dir" in approve.command(tmp_path)
