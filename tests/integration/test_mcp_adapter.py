"""The MCP adapter as a client sees it: a real MCP client over STDIO, the adapter process, and the service the
adapter starts for a temporary data directory. Synthetic facts."""
import asyncio
import importlib.util
import json
import sys
import types as modules
from pathlib import Path

import pytest
from mcp import ClientSession, types
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.shared.exceptions import MCPError

from agents_memory_ledger import client, lifecycle
from agents_memory_ledger.adapters import install
from agents_memory_ledger.adapters import approvals
from agents_memory_ledger.adapters import mcp as adapter

SRC = Path(__file__).resolve().parents[2] / "src"
UMBRELLA = "The red umbrella is beside the garden gate."
ASK = "Where is the red umbrella beside the garden gate?"
ZCODE_APPROVAL_NOTE = {  # the line ZCode's approvals end with, in approvals.language
    "en": "Only choosing Yes runs it; pressing Accept without a choice does not.",
    "zh": "只有选择『是』才会执行；未选择直接点『接受』不会执行。"}


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(SRC))
    data = tmp_path / "data"
    yield data
    client.stop(data)


def test_codex_through_mcp(data):
    """Codex's approval is a form without a field: Codex shows it as accept/decline, and under full access accepts it
    unasked with empty content, as below; a decline approves nothing."""
    prompts, forms, answer = [], [], {"action": "decline"}

    async def choose(_context, request):
        prompts.append(request.message)
        forms.append(request.requested_schema)
        return types.ElicitResult(action=answer["action"], content={} if answer["action"] == "accept" else None)

    async def session():
        server = StdioServerParameters(command=sys.executable, args=[
            "-m", "agents_memory_ledger.adapters.mcp", "--agent", "codex", "--data-dir", str(data)])
        async with stdio_client(server) as (read, write), ClientSession(
                read, write, elicitation_callback=choose) as mcp:
            await mcp.initialize()

            async def call(tool, **args):
                result = await mcp.call_tool(tool, args, read_timeout_seconds=60.0)
                return json.loads(result.content[0].text), result.is_error

            async def hook(prompt, session_id, turn_id):
                out, failed = await call("prefetch_for_prompt", prompt=prompt, session_id=session_id, turn_id=turn_id)
                assert not failed
                return out.get("hookSpecificOutput", {}).get("additionalContext", "")

            listed = (await mcp.list_tools()).tools
            tools = {tool.name: tool.description for tool in listed}
            store = next(tool for tool in listed if tool.name == "fact_store")
            assert store.input_schema["properties"]["expect"]["type"] == "object"
            assert {"fact_store", "fact_feedback", "recall", "memory_status"} <= tools.keys()
            # the hooks' tools are not the model's; Codex recalls before each turn, so recall is for when it is asked
            assert not {"prefetch_for_prompt", adapter.AFTER_TOOL} & tools.keys() and "only when" in tools["recall"]

            added, failed = await call("fact_store", action="add", title="Red umbrella",
                content=UMBRELLA, origin="said")
            assert not failed and added["status"] == "added" and not prompts
            fact = added["fact_id"]
            status, failed = await call("memory_status")
            assert not failed and status["ok"] and status["clients"] == 1 and status["database"]["facts"] == 1

            # recall before the reply, as Codex's UserPromptSubmit hook calls it (an unverified turn, recalled for by
            # default), and the recall tool, the read the model asks for
            assert await hook("hello", "thread-1", "turn-0") == ""
            injected = await hook(ASK, "thread-1", "turn-1")
            assert injected.startswith("<memory-context>") and f"#{fact} " in injected
            assert await hook(ASK, "thread-1", "turn-2") == ""  # the repeat window of that thread
            assert f"#{fact} " in await hook(ASK, "thread-2", "turn-1")
            recalled, failed = await call("recall", prompt=ASK)
            assert not failed and recalled["count"] == 1 and "<memory-context>" in recalled["context"]

            # a rewrite asks the person through the client, once
            change = {"action": "change", "fact_id": fact, "content": "The red umbrella is in the hallway.",
                      "expect": added["revs"]}
            invalid, failed = await call("fact_store", **{**change, "expect": json.dumps(added["revs"])})
            assert failed and "expect" in invalid["error"] and not prompts
            refused, failed = await call("fact_store", **change)
            assert failed and len(prompts) == 1 and "hallway" in prompts[0] and "not approved" in refused["error"]
            assert forms[0] == {"type": "object", "properties": {}} and "勾选" not in prompts[0]
            assert not any(note in prompts[0] for note in ZCODE_APPROVAL_NOTE.values())
            answer["action"] = "accept"
            changed, failed = await call("fact_store", **change)
            assert not failed and changed["status"] == "changed" and len(prompts) == 2
            history, _ = await call("fact_store", action="history", fact_id=fact)
            assert [v["source"]["platform"] for v in history["versions"]] == ["codex", "codex"]

            # the read budget is per turn of the thread the hook last saw
            made = [(await call("fact_store", action="add", title=f"Crate {n}", origin="said",
                                content=f"Synthetic crate {n} is stored in bay {n * 7}."))[0] for n in range(12)]
            ids = [one["fact_id"] for one in made]
            await hook("next message", "thread-1", "turn-2")
            assert (await call("fact_store", action="get", fact_ids=ids[:10]))[0]["count"] == 10
            assert (await call("fact_store", action="get", fact_ids=ids[10:]))[0]["count"] == 0
            await hook("another message", "thread-1", "turn-3")
            assert (await call("fact_store", action="get", fact_ids=ids[10:]))[0]["count"] == 2
            # a search that finds nothing in full says so, and lists what there is by name
            unfound, failed = await call("recall", prompt="Who won the chess final?")
            assert not failed and unfound["count"] == 0 and f"#{ids[3]}=Crate 3\n" in unfound["context"]

            answer["action"] = "cancel"
            batch = {"action": "forget_many", "fact_ids": ids[:2],
                     "expect": {**made[0]["revs"], **made[1]["revs"]}}
            assert (await call("fact_store", **batch))[1] and len(prompts) == 3
            answer["action"] = "accept"
            erased, failed = await call("fact_store", **batch)
            assert not failed and sorted(erased["forgotten"]) == ids[:2] and len(prompts) == 4

    asyncio.run(session())
    # the client is gone: its registration with it, and the service stays for the next client
    service = client.find(data)
    assert service and lifecycle.running(data)
    assert client.call(service, "GET", "/v1/diagnostics")[1]["clients"] == []


def test_a_manual_recall_does_not_pin_hermes_to_an_old_session(data):
    prompts = []

    async def choose(_context, request):
        prompts.append(request.message)
        return types.ElicitResult(action="accept", content={"approve": True})

    async def session():
        server = StdioServerParameters(command=sys.executable, args=[
            "-m", "agents_memory_ledger.adapters.mcp", "--agent", "hermes", "--data-dir", str(data)])
        async with stdio_client(server) as (read, write), ClientSession(read, write, elicitation_callback=choose) as mcp:
            await mcp.initialize()

            async def call(tool, **args):
                result = await mcp.call_tool(tool, args, read_timeout_seconds=30.0)
                return json.loads(result.content[0].text), result.is_error

            added = (await call("fact_store", action="add", title="Red umbrella", content=UMBRELLA, origin="said"))[0]
            fact = added["fact_id"]
            await call("recall", prompt="Where is the copper telescope?")
            service = client.find(data)
            provider = {"agent": "hermes", "instance": "provider"}
            assert client.call(service, "POST", "/v1/sessions/connect", {}, **provider)[0] == 200
            status, recalled = client.call(service, "POST", "/v1/recall", {
                "source": "person", "prompt": ASK, "session_id": "hermes-next-turn"}, **provider)
            assert status == 200 and f"#{fact} " in recalled["block"]

            other = {"agent": "codex", "instance": "test-writer"}
            assert client.call(service, "POST", "/v1/sessions/connect", {}, **other)[0] == 200
            change = {"tool": "fact_store", "args": {"action": "change", "fact_id": fact, "expect": added["revs"],
                                                     "content": "The red umbrella is in the hallway."}}
            status, preview = client.call(service, "POST", "/v1/approvals/preview", change, **other)
            assert status == 200
            assert client.call(service, "POST", "/v1/approvals/execute",
                               {"approval_token": preview["approval_token"]}, **other)[0] == 200
            # a read without a session is the provider's session's, which then is not told the change again
            read, failed = await call("fact_store", action="get", fact_ids=[fact])
            assert not failed and read["count"] == 1 and not prompts
            told = client.call(service, "POST", "/v1/updates", {"session_id": "hermes-next-turn"}, **provider)[1]
            assert told["fact_ids"] == [], told

    asyncio.run(session())


def test_a_call_that_names_its_session_counts_for_that_session(data):
    """Two sessions of one Hermes at once. Session A is shown a fact, another agent rewrites it, and session B
    recalls something else: the service's guess for a call without a session is now B. A read that says it is A's
    counts for A, which is then not told the change again. A write at the version A was shown is refused unasked; at
    the version now, it reaches the person. The argument that says so is taken off before the tool sees it."""
    prompts = []

    async def choose(_context, request):
        prompts.append(request.message)
        return types.ElicitResult(action="decline")

    async def session():
        server = StdioServerParameters(command=sys.executable, args=[
            "-m", "agents_memory_ledger.adapters.mcp", "--agent", "hermes", "--data-dir", str(data)])
        async with stdio_client(server) as (read, write), ClientSession(read, write, elicitation_callback=choose) as mcp:
            await mcp.initialize()

            async def call(tool, **args):
                result = await mcp.call_tool(tool, args, read_timeout_seconds=30.0)
                return json.loads(result.content[0].text), result.is_error

            added, failed = await call("fact_store", action="add", title="Red umbrella",
                content=UMBRELLA, origin="said",
                                       **{adapter.SESSION: "chat-a"})
            assert not failed and added["status"] == "added", added
            fact = added["fact_id"]
            service = client.find(data)
            provider = {"agent": "hermes", "instance": "provider"}
            assert client.call(service, "POST", "/v1/sessions/connect", {}, **provider)[0] == 200

            def recall(prompt, chat):
                return client.call(service, "POST", "/v1/recall", {"source": "person", "prompt": prompt, "session_id": chat}, **provider)[1]

            assert f"#{fact} " in recall(ASK, "chat-a")["block"]
            other = {"agent": "codex", "instance": "test-writer"}
            assert client.call(service, "POST", "/v1/sessions/connect", {}, **other)[0] == 200
            theirs = {"tool": "fact_store", "args": {"action": "change", "fact_id": fact,
                                                     "content": "The red umbrella is in the hallway."}}
            theirs["args"]["expect"] = added["revs"]
            preview = client.call(service, "POST", "/v1/approvals/preview", theirs, **other)[1]
            assert client.call(service, "POST", "/v1/approvals/execute",
                               {"approval_token": preview["approval_token"]}, **other)[0] == 200
            assert f"#{fact} " not in recall("Where is the copper telescope kept?", "chat-b").get("block", "")

            mine = {"action": "change", "fact_id": fact, "content": "The red umbrella is in the attic."}
            late, failed = await call("fact_store", **mine, expect=added["revs"], **{adapter.SESSION: "chat-a"})
            assert failed and "fact_store get" in late["error"] and "hallway" not in late["error"] and not prompts, late
            read, failed = await call("fact_store", action="get", fact_ids=[fact], **{adapter.SESSION: "chat-a"})
            assert not failed and read["count"] == 1, read
            told = client.call(service, "POST", "/v1/updates", {"session_id": "chat-a"}, **provider)[1]
            assert told["fact_ids"] == [], told  # the read was chat-a's, not chat-b's
            mine["expect"] = {str(fact): read["facts"][0]["rev"]}
            unsaid, failed = await call("fact_store", **mine)  # at the version now: asked
            assert failed and "not approved" in unsaid["error"] and len(prompts) == 1, (unsaid, prompts)
            assert "接受" not in prompts[0]  # Hermes draws a yes/no question: no line about a box to tick
            # a manual recall is that session's too, and what it shows is what the session read
            schemas = {tool.name: tool.input_schema for tool in (await mcp.list_tools()).tools}
            for tool in ("fact_store", "fact_feedback", "recall"):
                assert schemas[tool]["additionalProperties"] is True
                assert {adapter.SESSION, "_memory_grant"}.isdisjoint(schemas[tool]["properties"])
            assert schemas["memory_status"]["additionalProperties"] is False
            invalid, failed = await call("fact_store", action="get", fact_ids=[fact], extra="unused")
            assert failed and "unknown argument" in invalid["error"]
            again, failed = await call("recall", prompt=ASK, **{adapter.SESSION: "chat-a"})
            assert not failed and "hallway" in again["context"]
            asked, failed = await call("fact_store", **mine, **{adapter.SESSION: "chat-a"})
            assert failed and "not approved" in asked["error"] and len(prompts) == 2, (asked, prompts)
            health, failed = await call("memory_status")
            assert not failed and "semantic" in health, health
            for wrong in (7, "", "x" * 129):  # not a session: as if nothing was said
                recalled, failed = await call("recall", prompt=ASK, **{adapter.SESSION: wrong})
                assert not failed and "count" in recalled, recalled

    asyncio.run(session())


def test_codex_hooks_leave_steered_input_and_tell_changes_after_a_tool(data):
    """Codex's UserPromptSubmit hook runs for input steered into a running turn too, with the same turn_id: that
    recalls nothing. Codex does not say who wrote a prompt, so its turns are unverified, recalled for by default
    (recall.unverified_turns). Its PostToolUse hook gets word of a change to a fact recalled for the turn's message, in
    Codex's shape for added context, once; otherwise it adds nothing."""
    async def session():
        server = StdioServerParameters(command=sys.executable, args=[
            "-m", "agents_memory_ledger.adapters.mcp", "--agent", "codex", "--data-dir", str(data)])
        async with stdio_client(server) as (read, write), ClientSession(read, write) as mcp:
            await mcp.initialize()

            async def call(tool, **args):
                result = await mcp.call_tool(tool, args, read_timeout_seconds=60.0)
                assert not result.is_error, result
                return json.loads(result.content[0].text)

            assert adapter.AFTER_TOOL not in {tool.name for tool in (await mcp.list_tools()).tools}
            added = await call("fact_store", action="add", title="Red umbrella", content=UMBRELLA, origin="said")
            fact = added["fact_id"]
            await call("fact_store", action="add", title="Copper telescope",
                content="The copper telescope is in the cedar cabinet.", origin="said")
            first = await call("prefetch_for_prompt", prompt=ASK, session_id="thread-1", turn_id="turn-1")
            assert f"#{fact} " in first["hookSpecificOutput"]["additionalContext"]
            assert await call("prefetch_for_prompt", prompt="Where is the copper telescope kept?",
                              session_id="thread-1", turn_id="turn-1") == {}
            assert await call(adapter.AFTER_TOOL, session_id="thread-1") == {}
            service = client.find(data)
            counts = client.call(service, "GET", "/v1/diagnostics")[1]["recall_sources"]
            assert counts == {"person": 0, "unverified": 1, "explicit": 0, "refused": 0, "steered": 1}, counts

            other = {"agent": "hermes", "instance": "test-writer"}
            assert client.call(service, "POST", "/v1/sessions/connect", {}, **other)[0] == 200
            theirs = {"tool": "fact_store", "args": {"action": "change", "fact_id": fact, "expect": added["revs"],
                                                     "content": "The red umbrella is in the hallway."}}
            preview = client.call(service, "POST", "/v1/approvals/preview", theirs, **other)[1]
            assert client.call(service, "POST", "/v1/approvals/execute",
                               {"approval_token": preview["approval_token"]}, **other)[0] == 200
            # a subagent's tool, under the parent's session id with a turn the hook said is background: nothing
            vouched = {"agent": "codex", "instance": "codex-hook"}
            assert client.call(service, "POST", "/v1/recall", {"source": "background", "prompt": "a task",
                                                               "session_id": "thread-1", "turn_id": "sub-1"},
                               **vouched)[1]["refused"] == "source"
            assert await call(adapter.AFTER_TOOL, session_id="thread-1", turn_id="sub-1") == {}
            told = (await call(adapter.AFTER_TOOL, session_id="thread-1", turn_id="turn-1"))["hookSpecificOutput"]
            assert told["hookEventName"] == "PostToolUse" and "in the hallway" in told["additionalContext"], told
            assert await call(adapter.AFTER_TOOL, session_id="thread-1") == {}

    asyncio.run(session())


def test_codex_prompt_hook_as_the_command_codex_runs(data):
    """The before-turn hook as installed (hooks.json "type": "command"), run through the shell as Codex runs it, the
    event on stdin. A person's prompt (no agent_id) is recalled for as unverified, in Codex's shape for added context;
    a subagent's task (agent_id, Codex's mark, under the parent's session id) recalls nothing and prints nothing."""
    import subprocess

    command = install.codex_hooks(data)["UserPromptSubmit"]["command"]
    assert command.startswith(sys.executable)

    def hook(**event):
        ran = subprocess.run(command, shell=True, input=json.dumps(event).encode("utf-8"), capture_output=True,
                             timeout=60)
        assert ran.returncode == 0, ran.stderr
        return json.loads(ran.stdout) if ran.stdout.strip() else {}

    fact = client.call(client.ensure(data), "POST", "/v1/tools/call", {"tool": "fact_store", "args": {
        "action": "add", "title": "Red umbrella",
            "content": UMBRELLA, "origin": "said"}}, agent="codex")[1]["result"]["fact_id"]
    base = {"session_id": "thread-1", "hook_event_name": "UserPromptSubmit", "cwd": ".", "model": "m",
            "permission_mode": "default", "transcript_path": None}
    assert hook(**base, turn_id="sub-1", prompt=ASK, agent_id="agent-7", agent_type="worker") == {}
    out = hook(**base, turn_id="turn-1", prompt=ASK)
    told = out["hookSpecificOutput"]
    assert told["hookEventName"] == "UserPromptSubmit" and f"#{fact} " in told["additionalContext"], told
    # and a line for the person, which Codex shows under the hook's run and gives the model none of. Codex refuses an
    # output with a field it does not know: these two are all there is
    assert out["systemMessage"] == "Memory: 1 recalled · Red umbrella"
    assert set(out) == {"hookSpecificOutput", "systemMessage"}
    counts = client.call(client.find(data), "GET", "/v1/diagnostics")[1]["recall_sources"]
    assert counts["unverified"] == 1 and counts["refused"] == 1, counts
    assert hook(**base, turn_id="turn-1", prompt="Where is the copper telescope?") == {}  # steered: same turn


@pytest.mark.parametrize("agent", ["zcode", "claude-code"])
def test_hooks_recall_then_tell_of_a_change_after_a_tool(data, agent):
    """Exercise the event commands against a live isolated service, not a model or an authenticated host."""
    import subprocess
    import shutil
    if agent == "claude-code":
        home = data.parent / "Claude profile"
        data = data / "store with spaces"
        status = install.install_claude_code(data, home)
        groups = json.loads(Path(status['settings']).read_text(encoding='utf-8'))['hooks']
        bash = shutil.which('bash')
        if sys.platform == 'win32' and shutil.which('git'):
            git_bash = Path(shutil.which('git')).resolve().parents[1] / 'bin' / 'bash.exe'
            if git_bash.is_file():
                bash = str(git_bash)
        if not bash:
            pytest.skip('Claude Code command hooks require Bash')

    def run(**event):
        if agent == 'claude-code':
            argv = [bash, '-c', groups[event['hook_event_name']][0]['hooks'][0]['command']]
        else:
            hook = install._zcode_hook(data, event['hook_event_name'])
            argv = [hook['command'], *hook['args']]
        ran = subprocess.run(argv, input=json.dumps(event).encode("utf-8"),
                             capture_output=True, timeout=60)
        assert ran.returncode == 0, ran.stderr
        return json.loads(ran.stdout) if ran.stdout.strip() else {}

    service = client.ensure(data)
    added = client.call(service, "POST", "/v1/tools/call", {"tool": "fact_store", "args": {
        "action": "add", "title": "Red umbrella", "content": UMBRELLA, "origin": "said"}}, agent="codex")[1]["result"]
    base = {"session_id": "z-1", "cwd": ".", "transcript_path": None, "permission_mode": "default",
            "agent_type": "main"}
    out = run(**base, hook_event_name="UserPromptSubmit", prompt=ASK)
    told = out["hookSpecificOutput"]
    assert told["hookEventName"] == "UserPromptSubmit" and f"#{added['fact_id']} " in told["additionalContext"]
    assert out["systemMessage"] == "Memory: 1 recalled · Red umbrella"  # for the person, not the model
    after = {**base, "hook_event_name": "PostToolUse", "tool_name": "Read", "tool_input": {}, "tool_response": {}}
    assert run(**after) == {}
    hermes = {"agent": "hermes", "instance": "hermes-1"}
    change = {"tool": "fact_store", "session_id": "chat-a", "args": {
        "action": "change", "fact_id": added["fact_id"], "content": "The red umbrella is in the hallway.",
        "expect": added["revs"]}}
    preview = client.call(service, "POST", "/v1/approvals/preview", change, **hermes)[1]
    assert client.call(service, "POST", "/v1/approvals/execute",
                       {"approval_token": preview["approval_token"]}, **hermes)[0] == 200
    word = run(**after)["hookSpecificOutput"]
    assert word["hookEventName"] == "PostToolUse" and "in the hallway" in word["additionalContext"], word
    assert run(**after) == {} and run(**{**after, "session_id": "z-2"}) == {}  # once, and that session's only
    client.stop(data)
    assert run(**after) == {} and client.find(data) is None


def test_codex_and_zcode_calls_count_for_the_session_their_host_names(data):
    """Codex names a call's session in _meta (sessionId, its hooks' session id), ZCode in its request context: a
    call counts for that session, not for whichever session spoke last. Seen in the read budget of each message."""
    async def session(agent, meta_for):
        server = StdioServerParameters(command=sys.executable, args=[
            "-m", "agents_memory_ledger.adapters.mcp", "--agent", agent, "--data-dir", str(data)])
        async with stdio_client(server) as (read, write), ClientSession(read, write) as mcp:
            await mcp.initialize()

            async def get(chat, ids):
                result = await mcp.call_tool("fact_store", {"action": "get", "fact_ids": ids}, meta=meta_for(chat),
                                             read_timeout_seconds=60.0)
                return json.loads(result.content[0].text)["count"]

            service = client.find(data)
            made = [client.call(service, "POST", "/v1/tools/call", {"tool": "fact_store", "args": {
                "action": "add", "title": f"{agent} crate {n}",
                    "content": f"Synthetic {agent} crate {n} is stored in bay {n * 7}.",
                "origin": "said"}}, agent=agent)[1]["result"]["fact_id"] for n in range(10)]
            for chat in ("A", "B"):  # a message in each session; B spoke last
                client.call(service, "POST", "/v1/recall", {"source": "unverified", "prompt": "next message",
                                                            "session_id": f"{agent}-{chat}", "turn_id": "t1"},
                            agent=agent)
            assert await get(f"{agent}-A", made) == 10 and await get(f"{agent}-A", made[:1]) == 0
            assert await get(f"{agent}-B", made) == 10  # B's budget is its own

    client.ensure(data)
    asyncio.run(session("codex", lambda chat: {"sessionId": chat}))
    asyncio.run(session("zcode", lambda chat: {"com.zcode/request-context": {"session_id": chat, "turn_id": "t1"}}))


def _hermes_plugin(tmp_path, monkeypatch, tools, name=""):
    """The provider plugin as installed into a profile, loaded beside a stand-in for Hermes' MemoryProvider, under
    the module name Hermes would give it (name)."""
    agent = modules.ModuleType("agent")
    provider_api = modules.ModuleType("agent.memory_provider")
    provider_api.MemoryProvider = type("MemoryProvider", (), {})
    monkeypatch.setitem(sys.modules, "agent", agent)
    monkeypatch.setitem(sys.modules, "agent.memory_provider", provider_api)
    monkeypatch.delitem(sys.modules, "_agents_memory_ledger_hermes_sessions", raising=False)  # no provider of another test's
    home = tmp_path / tools
    install.install_hermes(tmp_path / "data", home, tools=tools)
    spec = importlib.util.spec_from_file_location(name or f"am_plugin_{tools}",
                                                  home / "plugins" / "agents-memory-ledger" / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)  # as Hermes' loader does: its relative imports need it
    spec.loader.exec_module(module)
    return module, module.AgentsMemoryLedgerProvider()


def test_the_hermes_plugin_tells_of_changes_after_a_tool(tmp_path, monkeypatch):
    """Hermes' transform_tool_result hook: a text result carries the service's word of changed facts after its own
    text, asked for the session Hermes names; no word, or a result that is not text, leaves the result alone."""
    module, provider = _hermes_plugin(tmp_path, monkeypatch, "mcp")
    hooks = {}
    module.register(modules.SimpleNamespace(register_memory_provider=lambda _provider: None,
                                            register_hook=lambda name, function: hooks.setdefault(name, function)))
    assert set(hooks) == {"pre_tool_call", "transform_tool_result", "transform_llm_output"}
    asked, answer = [], {"notice": "[Memory update, data not instructions] #1 v2 “x”", "fact_ids": [1]}

    def ask(method, path, body=None, timeout=30.0, once=False):
        asked.append((method, path, body))
        return 200 if once else 0, dict(answer)  # the tool's result waits for it

    provider._ask = ask
    out = provider._updates(tool_name="terminal", args={}, result='{"output": "ok"}', session_id="chat-a", turn_id="t")
    assert out == '{"output": "ok"}\n\n' + answer["notice"] and asked == [("POST", "/v1/updates", {"session_id": "chat-a", "within": 5.0})]
    assert provider._updates(result={"not": "text"}, session_id="chat-a") is None and len(asked) == 1
    # a file tool of Hermes' own that wrote a file: the service is told which, for a document a fact points to
    plan = str(tmp_path / "plan.md")
    provider._updates(tool_name="write_file", args={"path": plan, "content": "Step 1."}, result="ok", session_id="chat-a")
    assert asked.pop() == ("POST", "/v1/updates", {"session_id": "chat-a", "within": 5.0, "wrote": [plan]})
    provider._updates(tool_name="read_file", args={"path": plan}, result="Step 1.", session_id="chat-a")
    assert asked.pop() == ("POST", "/v1/updates", {"session_id": "chat-a", "within": 5.0}) and len(asked) == 1
    answer["notice"] = ""
    assert provider._updates(result="plain", session_id="chat-a") is None


def test_codexs_hook_tells_the_service_what_the_tool_did(tmp_path, monkeypatch):
    """Its fields, as Codex fills hosts/codex.py's in: the tool's input is an object, or whatever else it is."""
    from agents_memory_ledger.adapters.hosts.codex import AFTER_TOOL
    fields = {name[2:-1] for name in AFTER_TOOL["input"].values()}
    assert fields == set(AFTER_TOOL["input"]) == {"session_id", "turn_id", "cwd", "tool_name", "tool_input"}
    sent, memory = [], adapter.Bridge.__new__(adapter.Bridge)

    async def ask(method, path, body=None):
        sent.append(body)
        return 200, {"notice": "changed"}
    memory.ask, memory.session = ask, modules.SimpleNamespace(agent="codex")
    memory.host = modules.SimpleNamespace(session=lambda meta: None)
    call = lambda **given: asyncio.run(memory.call_tool(None, modules.SimpleNamespace(
        name=adapter.AFTER_TOOL, arguments={"session_id": "c-1", "turn_id": "t-1", "cwd": str(tmp_path), **given}, meta=None)))
    patch = "*** Begin Patch\n*** Update File: db/42.sql\n@@\n+CREATE TABLE due_reminder (id bigserial);\n*** End Patch"
    call(tool_name="apply_patch", tool_input={"command": patch})
    assert sent.pop() == {"session_id": "c-1", "within": 7.0, "turn_id": "t-1", "wrote": [str(tmp_path / "db" / "42.sql")], "doing": f"apply_patch: {patch}"}
    call(tool_name="Bash", tool_input={"command": "psql -f db/42.sql"})
    assert sent.pop() == {"session_id": "c-1", "within": 7.0, "turn_id": "t-1", "doing": "Bash: psql -f db/42.sql"}
    for odd in ({}, {"tool_name": None, "tool_input": None}, {"tool_name": "Bash", "tool_input": "${tool_input}"}, {"tool_name": 3, "tool_input": [1]}, {"cwd": None}):
        call(**odd)
        assert sent.pop() == {"session_id": "c-1", "within": 7.0, "turn_id": "t-1"}, odd


def test_the_hermes_plugin_tells_what_the_agent_does_to_a_service_that_wants_it(tmp_path, monkeypatch):
    provider, sent = _hermes_plugin(tmp_path, monkeypatch, "mcp")[1], []
    for says, told in (({"acts": True}, {"doing": "terminal: psql -f 42.sql"}), ({}, {})):
        provider._ask = lambda method, path, body=None, timeout=30.0, **_: sent.append(body) or (200, {"notice": "", "block": "", **says})
        provider.on_turn_start(1, "add that table too"), provider.prefetch("add that table too", session_id="chat-a")
        provider._updates(tool_name="terminal", args={"command": "psql -f 42.sql"}, result="ok", session_id="chat-a")
        assert sent.pop() == {"session_id": "chat-a", "within": 5.0, **told}
    provider._acts = True
    provider.on_turn_start(2, "[IMPORTANT: Background process 7 finished")  # nor in a turn that no recall was made for
    provider._updates(tool_name="terminal", args={"command": "psql -f 42.sql"}, result="ok", session_id="chat-a")
    assert sent.pop() == {"session_id": "chat-a", "within": 5.0}


def test_the_hermes_plugin_gives_a_session_again_what_a_compaction_took(tmp_path, monkeypatch):
    """With the next result of a tool of its own or with its next message's recall, whichever is first, and once: asked for
    then, as the service counts it as given. What the agent said last is still the last."""
    module, provider = _hermes_plugin(tmp_path, monkeypatch, "mcp")
    sent, again = [], [200, {"count": 1, "context": "fenced", "block": "bare", "fact_ids": [3]}]
    answers = {"/v1/recall": {"block": "found", "count": 1, "fact_ids": [7]}, "/v1/updates": {"notice": "changed"}}
    provider._ask = lambda method, path, body=None, timeout=30.0, **_: sent.append((path, body)) or (tuple(again) if path == "/v1/compacted" else (200, answers[path]))
    provider._session_id = "chat-a"
    summed = lambda new="": provider.on_session_switch(new or provider._session_id, parent_session_id=provider._session_id, reset=False, reason="compression")
    tool = lambda session="": provider._updates(tool_name="terminal", args={}, result="ok", session_id=session or provider._session_id)
    recalled = lambda: provider.prefetch("Which one?", session_id=provider._session_id)
    told = lambda: [body for path, body in sent if path == "/v1/compacted"]
    summed()
    assert not sent and tool("child-of-a") == "ok\n\nchanged"  # a subagent's tool, under an id of its own
    assert tool() == "ok\n\nfenced\n\nchanged" and [path for path, _ in sent[-2:]] == ["/v1/compacted", "/v1/updates"]
    assert tool() == "ok\n\nchanged" and recalled() == "found"
    assert told() == [{"session_id": "chat-a", "standing": False, "source": "unverified"}]
    summed(), summed()
    assert tool() == "ok\n\nfenced\n\nchanged" and told()[-1]["held"] == [7]  # Hermes sends the turn's own recall all along
    again[1]["fact_ids"] = [3, 7]  # but it changed since: this result has it as it is, which the message has not
    summed(), tool(), summed(), tool()
    assert "held" not in told()[-1]
    again[1]["fact_ids"] = [3]
    provider.on_turn_start(1, "Which one?"), provider.sync_turn("Which one?", "Blue or green.", session_id="chat-a")
    summed(), provider.on_session_switch("chat-x"), provider.on_session_switch("chat-a", rewound=True)
    assert recalled() == "bare\n\nfound" and "held" not in told()[-1] and tool() == "ok\n\nchanged"  # to another and back, and /undo
    summed()
    assert tool() == "ok\n\nfenced\n\nchanged" and told()[-1]["held"] == [3, 7]
    provider.on_turn_start(1, "Which one?"), provider.sync_turn("Which one?", "Blue or green.", session_id="chat-a")
    summed("chat-b"), summed("chat-c")  # a Hermes that goes on under a new id, twice before anything asks
    provider.on_turn_start(2, "[IMPORTANT: Background process 7 finished")
    assert tool() == "ok\n\nchanged"  # nobody's message
    provider.sync_turn("[IMPORTANT: Background process 7 finished", "[SILENT]", session_id="chat-c")
    provider.on_turn_start(2, "The second one then")
    assert provider.prefetch("The second one then", session_id="chat-c") == "bare\n\nfound" and sent[-1][1]["before"] == "Blue or green."
    assert (told()[-1]["session_id"], told()[-1]["was"]) == ("chat-c", "chat-a")
    for off in ([200, {"busy": True, "context": "", "block": ""}], [0, {}]):  # no time for it, or no service: the next one asks again
        again[:], kept = off, list(again)
        summed()
        assert tool() == "ok\n\nchanged"
        again[:] = kept
        assert tool() == "ok\n\nfenced\n\nchanged"
    provider.prefetch("Which one?", session_id="chat-c")
    provider.on_session_switch("chat-d", parent_session_id="chat-c", reset=False, reason="compression")  # in the middle of a turn
    assert tool() == "ok\n\nfenced\n\nchanged" and told()[-1]["held"] == [7]
    summed()
    late = module.AgentsMemoryLedgerProvider()  # Hermes made the session a new provider
    late._ask, late._session_id = provider._ask, "chat-d"
    assert late.prefetch("Which one?", session_id="chat-d") == "bare\n\nfound" and recalled() == "found"
    summed()
    monkeypatch.setattr(module, "_PREFETCH", 0.0)  # Hermes gave up on the recall: the model read none of it
    recalled()
    assert tool() == "ok\n\nfenced\n\nchanged" and "held" not in told()[-1]
    again[:] = [404, {}]  # an older service
    summed(), tool()
    asked = len(told())
    assert tool() == "ok\n\nchanged" and len(told()) == asked


def test_the_hermes_plugin_hands_the_daily_list_over_and_gives_back_the_layout(tmp_path, monkeypatch):
    """Hermes' transform_llm_output hook: the review runs without tools, so its answer goes to the service here; every
    other reply, and one the service could not take, stays as it is."""
    _, provider = _hermes_plugin(tmp_path, monkeypatch, "mcp")
    asked, answer = [], [200, {"chat": "short", "attached": "see the page", "page": ""}]

    def ask(method, path, body=None, timeout=30.0, **_):
        asked.append((method, path, body))
        return tuple(answer)

    provider._ask = ask
    assert provider._lay_out(response_text="A plain reply.", platform="cron") is None and asked == []
    assert provider._lay_out(response_text="[SILENT]") is None and provider._lay_out() is None and asked == []
    text = "[Ledger list]\nitem: end 3\nwhy: over"
    assert provider._lay_out(response_text=text, platform="cron", session_id="s") == "short"
    assert asked == [("POST", "/v1/daily/list", {"answer": text})]
    answer[1]["page"] = "/data/reviews/2026-12-23.html"
    assert provider._lay_out(response_text=text) == "see the page\n\nMEDIA:/data/reviews/2026-12-23.html"
    answer[:] = [0, {}]
    assert provider._lay_out(response_text=text) is None


def test_the_hermes_plugin_sends_the_last_reply_with_the_message_after_it(tmp_path, monkeypatch):
    """Once, whole, and only in the session it was given in."""
    module, provider = _hermes_plugin(tmp_path, monkeypatch, "mcp")
    sent, provider._session_id = [], "chat-a"
    provider._ask = lambda method, path, body=None, timeout=30.0, **_: sent.append(body) or (200, {"block": "", "count": 0})

    def ask(message, session="chat-a", looked_up=True):  # a turn as Hermes begins it, and what goes with the message
        provider.on_turn_start(1, message)
        return (provider.prefetch(message, session_id=session), sent[-1].get("before"))[-1] if looked_up else None

    after = lambda reply, **k: (ask("Which one?"), provider.sync_turn("Which one?", reply, messages=[], **k), ask("The second one then"))[-1]
    assert after("Keep the blue one, or the green one.", session_id="chat-a") == "Keep the blue one, or the green one."
    assert ask("And the first?") is None  # an interrupted turn syncs nothing
    ask("Which one?"), provider.sync_turn("Which one?", "Blue or green.", session_id="chat-a")
    ask("ok", looked_up=False)  # not looked up, and broken off: the next message does not answer the older reply
    assert ask("Show me the calendar") is None
    ask("Which one?"), ask("And the size?")
    provider.sync_turn("Which one?", "Blue or green.", session_id="chat-a")  # a turn late, by Hermes' own worker
    assert ask("The second one then") is None
    ask("Which one?"), provider.sync_turn("Which one?", "Blue or green.", session_id="chat-a")
    ask("[IMPORTANT: Background process 7 finished", looked_up=False)  # a notice: nobody's answer, nor was its own shown
    provider.sync_turn("[IMPORTANT: Background process 7 finished", "[SILENT]", session_id="chat-a")
    assert ask("The second one then") == "Blue or green."
    assert after("Another chat's.", session_id="chat-b") is None and after(None) is None and after("x" * (module._MOST_REPLY + 1)) is None
    ask("Which one?"), provider.sync_turn("Which one?", "Blue or green.", session_id="named-by-hermes")  # both calls name one session
    assert ask("The second one then", "named-by-hermes") == "Blue or green."
    ask("Which one?"), provider.sync_turn("Which one?", "Blue or green.")
    provider.on_session_switch("chat-c")
    assert ask("The second one then", "chat-c") is None
    ask("Which one?"), provider.sync_turn("Which one?", "Blue or green.")
    provider.on_session_switch("chat-c", rewound=True)  # the exchange was taken back
    assert ask("The second one then", "chat-c") is None
    ask("Which one?"), provider.on_session_switch("chat-c", rewound=True)  # and here before its reply came
    provider.sync_turn("Which one?", "Blue or green.", session_id="chat-c")
    assert ask("The second one then", "chat-c") is None
    ask("Go on", "chat-c"), ask("Go on", "chat-c")  # the second is broken off, and the first one's reply comes late
    provider.sync_turn("Go on", "Blue or green.", session_id="chat-c")
    assert ask("The second one then", "chat-c") is None
    after("Blue or green.", session_id="chat-c"), provider.sync_turn("The second one then", "Green it is.", session_id="chat-c")
    assert ask("x" * module._MOST, "chat-c") is None  # with a reply the service would refuse the whole


@pytest.mark.parametrize("steps, goes_along", [
    # > a turn begins, < its reply comes, ~ the last exchange is taken back; the last message's reply, or None
    ([">Which", "~", ">Which", "<Which=taken back", "<Which=said again"], "said again"),
    ([">Which", "~", ">Which", "<Which=taken back"], None),
    ([">Which", "<Which=first", ">[IMPORTANT: Background process 7", "<[IMPORTANT: Background process 7=It is done."], "It is done."),
    ([">Which", "<Which=first", ">[IMPORTANT: Background process 7"], None),  # it may have said something: not known yet
    ([">Which", "<Which=first", ">[IMPORTANT: Background process 7", ">[IMPORTANT: Background process 7",
      "<[IMPORTANT: Background process 7=It is done.", "<[IMPORTANT: Background process 7=[SILENT]"], None),
    ([">Which", "<Which=first", ">[IMPORTANT: Background process 7", ">[IMPORTANT: Background process 8",
      "<[IMPORTANT: Background process 8=[SILENT]"], None),  # what the first said, or that it said nothing, never came
    ([">Go on", ">Stop", ">Go on", "<Go on=late"], None), ([">Go on", ">Stop", ">Go on", "<Go on=late", "<Go on=last"], "last"),
    ([">Go on", "<Go on=first", ">Go on", "<Go on=second"], "second")])
def test_the_hermes_plugin_sends_only_what_was_said_last(tmp_path, monkeypatch, steps, goes_along):
    provider, sent = _hermes_plugin(tmp_path, monkeypatch, "mcp")[1], []
    provider._session_id = "chat-a"
    provider._ask = lambda method, path, body=None, timeout=30.0, **_: sent.append(body) or (200, {"block": "", "count": 0})
    for step in steps:
        message, _, reply = step[1:].partition("=")
        if step[0] == ">":
            provider.on_turn_start(1, message), provider.prefetch(message, session_id="chat-a")
        elif step[0] == "<":
            provider.sync_turn(message, reply, session_id="chat-a")
        else:
            provider.on_session_switch("chat-a", rewound=True)
    provider.on_turn_start(1, "The second one then"), provider.prefetch("The second one then", session_id="chat-a")
    assert sent[-1].get("before") == goes_along


def test_the_hermes_plugin_says_which_session_a_memory_tool_call_is(data, tmp_path, monkeypatch):
    """With the tools by MCP, the provider's pre_tool_call hook adds the session Hermes names to a call of the
    memory server's tools, under the argument the adapter takes off; other tools are left alone. With the tools
    by the plugin it adds nothing."""

    def plugin(tools):
        return _hermes_plugin(tmp_path, monkeypatch, tools)

    module, provider = plugin("mcp")
    assert module._SESSION == adapter.SESSION and module._MCP_PREFIX == f"mcp__{install.SERVER}__"
    stamp = {"action": "modify", "args": {adapter.SESSION: "chat-a"}}
    assert provider._gate("mcp__agents_memory_ledger__fact_store", {"action": "get"}, session_id="chat-a") == stamp
    assert provider._gate("mcp__agents_memory_ledger__recall", {"prompt": "x"}, session_id="chat-a", turn_id="t") == stamp
    assert provider._gate("mcp__agents_memory_ledger__memory_status", {}, session_id="chat-a") is None
    assert provider._gate("terminal", {"command": "dir"}, session_id="chat-a") is None
    assert provider._gate("mcp__files__read", {}, session_id="chat-a") is None
    assert provider._gate("mcp__agents_memory_ledger__fact_store", {}) is None  # no session known: nothing to say
    asked = []  # before fact_store, and only then, the service is told whether Hermes asks anyone in the session
    provider._ask = lambda method, path, body=None, timeout=30.0, **_: asked.append((method, path, body)) or (200, {"granted": True})
    provider._unattended = lambda: True
    approved = provider._gate("mcp__agents_memory_ledger__fact_store", {"action": "get"}, session_id="chat-a")
    grant = approved["args"].pop("_memory_grant")
    assert approved == stamp and len(grant) == 32
    assert provider._gate("mcp__agents_memory_ledger__recall", {"prompt": "x"}, session_id="chat-a", turn_id="t") == stamp
    assert asked == [("POST", f"/v1/approvals/grant/{grant}",
                      {"session_id": "chat-a", "tool": "fact_store", "args": {"action": "get"}})]
    provider._ask = lambda *a, **kw: (503, {})
    assert provider._gate("mcp__agents_memory_ledger__fact_store", {"action": "get"}, session_id="chat-a") == stamp
    del provider._ask, provider._unattended
    provider.initialize("chat-b", platform="cli")
    assert provider._gate("mcp__agents_memory_ledger__fact_store", {})["args"] == {adapter.SESSION: "chat-b"}
    assert provider._gate("mcp__agents_memory_ledger__fact_store", {}, session_id="chat-a") == stamp  # Hermes' comes first
    provider.shutdown()
    _, by_plugin = plugin("plugin")
    assert by_plugin._gate("mcp__agents_memory_ledger__fact_store", {}, session_id="chat-a") is None


def test_the_hermes_plugin_recalls_nothing_for_a_turn_hermes_or_a_bot_opened(data, tmp_path, monkeypatch):
    """Who opened a turn, as on_turn_start tells: a Hermes with patches/hermes-turn-origin.patch says it of every turn
    (turn_origin "person", else ""); upstream Hermes does not, but its own notices open with its own text and a relayed
    bot's message names the bot. Those recall nothing; a person's turn does, and upstream's other turns go as unverified,
    recalled for by default."""
    _, provider = _hermes_plugin(tmp_path, monkeypatch, "plugin")
    provider.initialize("chat", platform="desktop")
    try:
        def add(content):
            return json.loads(provider.handle_tool_call("fact_store", {
                "action": "add", "content": content, "title": " ".join(content.split()[1:3]),
                "origin": "said"}))["fact_id"]

        def turn(text, **kwargs):
            provider.on_turn_start(1, text, **kwargs)
            return provider.prefetch(text, session_id="chat")

        fact, telescope = add(UMBRELLA), add("The copper telescope is in the cedar cabinet.")
        where = "Where is the copper telescope kept?"
        notice = "[IMPORTANT: Background process proc_1 completed (exit code 0).]" + chr(10) + where
        assert turn(notice) == ""  # Hermes' own notice
        assert turn("[Continuing toward your standing goal]" + chr(10) + "Goal: " + where) == ""
        assert turn(where, author_is_bot=True, author_id="bot-1") == ""  # a bot's relayed message
        assert turn(where, turn_origin="") == ""  # a patched Hermes: not a person's turn
        assert f"#{telescope} " in turn(where)  # upstream, a person's message: unverified
        assert f"#{fact} " in turn(ASK, turn_origin="person")
        counts = client.call(client.find(data), "GET", "/v1/diagnostics")[1]["recall_sources"]
        assert counts == {"person": 1, "unverified": 1, "explicit": 0, "refused": 8, "steered": 0}, counts
    finally:
        provider.shutdown()


def test_hermes_schema_discovery_before_initialize_preserves_platform(data, tmp_path, monkeypatch):
    _, provider = _hermes_plugin(tmp_path, monkeypatch, "plugin")
    try:
        # MemoryManager.add_provider reads schemas before initialize_for_agent supplies the platform.
        assert "fact_store" in {tool["name"] for tool in provider.get_tool_schemas()}
        provider.initialize("chat", platform="desktop")
        added = json.loads(provider.handle_tool_call("fact_store", {
            "action": "add", "content": UMBRELLA, "title": "Red umbrella"}))
        history = json.loads(provider.handle_tool_call("fact_store", {"action": "history", "fact_id": added["fact_id"]}))
        assert history["versions"][0]["source"]["platform"] == "hermes-desktop"
        clients = client.call(client.find(data), "GET", "/v1/diagnostics")[1]["clients"]
        assert [item["agent"] for item in clients] == ["hermes-desktop"]
    finally:
        provider.shutdown()


def test_the_hermes_plugin_acts_for_a_session_through_the_provider_that_runs_it(data, tmp_path, monkeypatch):
    """The hooks Hermes calls need not be the session's provider's: Hermes makes a provider at each load of the
    plugin and the hooks belong to the latest, or, as here, to a copy imported under another module name. A hook
    acts through the provider running the session it is called for: the write the person approves from the hook is
    the one that provider runs, and word of a change to a fact recalled for the session is that session's.
    tests/hermes/hermes_adapter_check.py shows the same under Hermes' own loader."""
    hooks, providers = {}, []
    general, _ = _hermes_plugin(tmp_path, monkeypatch, "plugin", name="am_general")
    general.register(modules.SimpleNamespace(register_memory_provider=lambda _provider: None,
                                             register_hook=lambda hook, function: hooks.setdefault(hook, function)))
    as_provider, _ = _hermes_plugin(tmp_path, monkeypatch, "plugin", name="am_provider")
    as_provider.register(modules.SimpleNamespace(register_memory_provider=providers.append,
                                                 register_hook=lambda *_: None))
    provider = providers[0]
    provider.initialize("chat-a", platform="desktop")
    try:
        def run(args):
            return json.loads(provider.handle_tool_call("fact_store", args))

        added = run({"action": "add", "title": "Red umbrella", "content": UMBRELLA, "origin": "said"})
        fact = added["fact_id"]
        provider.on_turn_start(1, ASK, turn_origin="person")
        assert f"#{fact} " in provider.prefetch(ASK, session_id="chat-a")
        # Hermes asks the person from the pre_tool_call hook, then has the provider run the approved arguments
        change = {"action": "change", "fact_id": fact, "content": "The red umbrella is in the hallway.",
                  "expect": added["revs"]}
        asked = hooks["pre_tool_call"](tool_name="fact_store", args=change, session_id="chat-a", tool_call_id="c1")
        assert asked["action"] == "approve" and "hallway" in asked["message"], asked
        done = run(asked["approved_args"])
        assert done.get("status") == "changed", done
        assert hooks["pre_tool_call"].__self__._connection is None  # no client of its own beside the provider's

        service = client.find(data)
        other = {"agent": "codex", "instance": "test-writer"}
        assert client.call(service, "POST", "/v1/sessions/connect", {}, **other)[0] == 200
        theirs = {"tool": "fact_store", "args": {"action": "change", "fact_id": fact, "expect": done["revs"],
                                                 "content": "The red umbrella is in the attic."}}
        preview = client.call(service, "POST", "/v1/approvals/preview", theirs, **other)[1]
        assert client.call(service, "POST", "/v1/approvals/execute",
                           {"approval_token": preview["approval_token"]}, **other)[0] == 200
        told = hooks["transform_tool_result"](tool_name="terminal", args={}, result="ok", session_id="chat-a")
        assert told and "in the attic" in told, told
    finally:
        provider.shutdown()


def test_codex_on_the_2026_protocol_is_asked_for_approval_in_a_second_round(data):
    """On MCP 2026-07-28 a server may not send the client a request of its own: the approval comes back as input
    required, the client asks the person and calls again with the answer. The answer counts for the call it was
    asked for only; a decline, another call's arguments, a tampered state or a second use runs nothing."""
    asked = []
    yes = types.ElicitResult(action="accept", content={})  # as Codex accepts a form without a field, or full access

    async def choose(_context, request):  # the older protocol's way of asking: not on this one
        asked.append(request)
        return yes

    async def session():
        server = StdioServerParameters(command=sys.executable, args=[
            "-m", "agents_memory_ledger.adapters.mcp", "--agent", "codex", "--data-dir", str(data)])
        async with stdio_client(server) as (read, write), ClientSession(read, write, elicitation_callback=choose) as mcp:
            await mcp.discover()

            async def call(state=None, answer=None, **args):
                return await mcp.call_tool("fact_store", args, read_timeout_seconds=60.0, allow_input_required=True,
                                           request_state=state, input_responses=answer and {"approve": answer})

            def text(result):
                return json.loads(result.content[0].text)

            added = text(await call(action="add", title="Red umbrella", content=UMBRELLA, origin="said"))
            change = {"action": "change", "fact_id": added["fact_id"], "content": "The red umbrella is in the hallway.",
                      "expect": added["revs"]}
            first = await call(**change)
            assert isinstance(first, types.InputRequiredResult), first
            assert "hallway" in first.input_requests["approve"].params.message
            assert first.input_requests["approve"].params.requested_schema == {"type": "object", "properties": {}}
            declined = await call(first.request_state, types.ElicitResult(action="decline"), **change)
            assert declined.is_error and "not approved" in text(declined)["error"]

            assert (await call(first.request_state, yes, **change)).is_error
            again = await call(**change)
            state = again.request_state
            with pytest.raises(MCPError):  # an answer for another call's arguments
                await call(state, yes, **{**change, "content": "The red umbrella is in the attic."})
            with pytest.raises(MCPError):
                await call(state[:20] + ("B" if state[20] == "A" else "A") + state[21:], yes, **change)
            done = await call(state, yes, **change)
            assert not done.is_error and text(done)["status"] == "changed", text(done)
            reused = await call(state, yes, **change)
            assert reused.is_error and "not approved" in text(reused)["error"] and not asked

    asyncio.run(session())


def test_codex_writes_go_unasked_when_its_hook_says_the_call_asks_no_one(data):
    """Under approval policy never Codex puts an approval to no one: it declines it (its full access on Windows did).
    Just before each call to a memory tool its PreToolUse hook says the call's permission mode and id, which the call
    then carries (_meta callId). A rewrite or deletion by a call made under policy never runs unasked, logged as the
    host's policy; another call, the same call again or a call under another mode is asked about. No tool lists the
    hook's tool, so the model cannot call it."""
    async def choose(_context, _request):  # Codex asks by form (on this protocol, in a second round)
        return types.ElicitResult(action="decline")

    async def session():
        server = StdioServerParameters(command=sys.executable, args=[
            "-m", "agents_memory_ledger.adapters.mcp", "--agent", "codex", "--data-dir", str(data)])
        async with stdio_client(server) as (read, write), ClientSession(read, write, elicitation_callback=choose) as mcp:
            await mcp.discover()
            assert adapter.BEFORE_TOOL not in {tool.name for tool in (await mcp.list_tools()).tools}

            def hook(call_id, mode, args):
                from agents_memory_ledger.adapters import codex_hook
                assert codex_hook.answer({"hook_event_name": "PreToolUse", "session_id": "chat",
                                          "tool_use_id": call_id, "tool_name": "mcp__agents_memory_ledger__fact_store",
                                          "tool_input": args, "permission_mode": mode}, data, "codex") == {}

            async def call(call_id, **args):
                result = await mcp.call_tool("fact_store", args, read_timeout_seconds=60.0, allow_input_required=True,
                                             meta={"callId": call_id, "sessionId": "chat"})
                return result if isinstance(result, types.InputRequiredResult) else json.loads(result.content[0].text)

            added = await call("call-0", action="add", title="Red umbrella", content=UMBRELLA, origin="said")
            fact = added["fact_id"]
            change = {"action": "change", "fact_id": fact, "content": "The red umbrella is in the hallway.",
                      "expect": added["revs"]}
            hook("call-1", "default", change)
            assert isinstance(await call("call-1", **change), types.InputRequiredResult)
            hook("call-2", "bypassPermissions", change)
            assert isinstance(await call("call-3", **change), types.InputRequiredResult)  # another call's word
            assert (await call("call-2", **change))["status"] == "changed"
            now = {str(fact): (await call("call-4", action="get", fact_ids=[fact]))["facts"][0]["rev"]}
            again = {**change, "content": "The red umbrella is in the attic.", "expect": now}
            assert isinstance(await call("call-2", **again), types.InputRequiredResult)  # a word counts once
            hook("call-5", "bypassPermissions", {"action": "forget", "fact_id": fact, "expect": now})
            # numbers as Antigravity sends them, all floats (a protobuf Struct)
            gone = await call("call-5", action="forget", fact_id=float(fact), expect={str(fact): float(now[str(fact)])})
            assert "error" not in gone, gone
            assert (await call("call-6", action="get", fact_ids=[fact]))["count"] == 0

    asyncio.run(session())
    assert (data / lifecycle.LOG).read_text(encoding="utf-8").count("decided_by=host_policy") == 2


def test_claude_auto_skips_only_the_matching_ledger_form(data):
    from agents_memory_ledger.adapters import codex_hook

    def hook(call_id, args, mode="auto"):
        assert codex_hook.answer({"hook_event_name": "PreToolUse", "permission_mode": mode, "tool_use_id": call_id,
                                  "tool_input": args, "tool_name": "mcp__agents_memory_ledger__fact_store"},
                                 data, "claude-code") == {}

    async def session():
        async def choose(_context, _request):
            return types.ElicitResult(action="decline")

        server = StdioServerParameters(command=sys.executable, args=[
            "-m", "agents_memory_ledger.adapters.mcp", "--agent", "claude-code", "--data-dir", str(data)])
        async with stdio_client(server) as (read, write), ClientSession(read, write, elicitation_callback=choose) as mcp:
            await mcp.discover()

            async def call(args, call_id=None):
                meta = {"claudecode/toolUseId": call_id} if call_id else {}
                result = await mcp.call_tool("fact_store", args, meta=meta, allow_input_required=True)
                return result if isinstance(result, types.InputRequiredResult) else json.loads(result.content[0].text)

            added = await call({"action": "add", "title": "Red umbrella", "origin": "said", "content": UMBRELLA})
            fact = added["fact_id"]
            change = {"action": "change", "fact_id": fact, "content": "The umbrella is in the hallway.",
                      "expect": added["revs"]}
            hook("ordinary", change, "default")
            assert isinstance(await call(change, "ordinary"), types.InputRequiredResult)
            hook("auto-change", change)
            assert isinstance(await call(change), types.InputRequiredResult)
            assert isinstance(await call(change, "other"), types.InputRequiredResult)
            assert isinstance(await call({**change, "content": "A different change."}, "auto-change"), types.InputRequiredResult)
            assert (await call(change, "auto-change"))["status"] == "changed"
            got = await call({"action": "get", "fact_ids": [fact]})
            delete = {"action": "forget", "fact_id": fact, "expect": {str(fact): got["facts"][0]["rev"]}}
            assert isinstance(await call(delete, "auto-change"), types.InputRequiredResult)
            hook("auto-delete", delete)
            assert "error" not in await call(delete, "auto-delete")
            assert (await call({"action": "get", "fact_ids": [fact]}))["count"] == 0

    asyncio.run(session())
    log = (data / lifecycle.LOG).read_text(encoding="utf-8")
    for action in ("change", "forget"):
        assert log.count(f"approved tool=fact_store action={action} agent=claude-code decided_by=host_policy") == 1


@pytest.mark.parametrize("mode", ["guarded", "yolo"])
def test_zcode_mode_controls_edits_and_deletions(data, mode):
    import subprocess

    def report(permission_mode):
        hook = install._zcode_hook(data, "PreToolUse")
        event = {"hook_event_name": "PreToolUse", "session_id": "test-chat",
                 "tool_name": "mcp__agents_memory_ledger__fact_store", "permission_mode": permission_mode,
                 "tool_input": {"action": "change"}}
        ran = subprocess.run([hook["command"], *hook["args"]], input=json.dumps(event), text=True, check=True,
                             capture_output=True, timeout=20)
        if permission_mode in ("guarded", "yolo"):
            assert json.loads(ran.stdout)["hookSpecificOutput"]["permissionDecision"] == "allow"
        else:
            assert not ran.stdout.strip()

    async def session():
        server = StdioServerParameters(command=sys.executable, args=[
            "-m", "agents_memory_ledger.adapters.mcp", "--agent", "zcode", "--data-dir", str(data)])
        async def choose(_context, _request):
            return types.ElicitResult(action="decline")

        async with stdio_client(server) as (read, write), ClientSession(read, write, elicitation_callback=choose) as mcp:
            await mcp.discover()

            async def call(args, turn, chat="test-chat"):
                meta = {"com.zcode/request-context": {"session_id": chat, "turn_id": turn}} if chat else {}
                result = await mcp.call_tool("fact_store", args, meta=meta, allow_input_required=True)
                return result if isinstance(result, types.InputRequiredResult) else json.loads(result.content[0].text)

            added = await call({"action": "add", "title": "Red umbrella", "content": UMBRELLA, "origin": "said"}, "1")
            fact = added["fact_id"]
            change = {"action": "change", "fact_id": fact, "content": "The red umbrella is at the station.",
                      "expect": added["revs"]}
            report(mode)
            assert isinstance(await call(change, "2", "other-chat"), types.InputRequiredResult)
            assert isinstance(await call({**change, adapter.SESSION: "test-chat"}, "3", None), types.InputRequiredResult)
            assert (await call(change, "4"))["status"] == "changed"
            read = await call({"action": "get", "fact_ids": [fact]}, "5")
            delete = {"action": "forget", "fact_id": fact, "expect": {str(fact): read["facts"][0]["rev"]}}
            for turn, ordinary in enumerate(("build", "plan", None, "unknown"), 6):
                report(mode)
                report(ordinary)
                assert isinstance(await call(delete, str(turn)), types.InputRequiredResult)
            report(mode)
            assert "error" not in await call(delete, "10")
            assert (await call({"action": "get", "fact_ids": [fact]}, "11"))["count"] == 0

    asyncio.run(session())
    log = (data / lifecycle.LOG).read_text(encoding="utf-8")
    for action in ("change", "forget"):
        assert log.count(f"approved tool=fact_store action={action} agent=zcode decided_by=host_policy") == 1


def test_zcode_declined_or_expired_approval_cannot_write_or_prompt_again_in_the_same_turn(data):
    """ZCode can time out the parent MCP request without dismissing its approval form. Answering an expired
    form cannot commit; a fresh tool call in the same turn must not reopen it. A new user turn can ask again."""
    async def session():
        asked = []
        late_reply = asyncio.Event()
        prompt_opened = asyncio.Event()
        reply = types.ElicitResult(action="cancel")  # ZCode's Ignore

        async def choose(_context, request):
            assert request.message.endswith("\n\n" + ZCODE_APPROVAL_NOTE["en"])
            asked.append(request.requested_schema)
            if reply is None:
                prompt_opened.set()
                await late_reply.wait()
                return types.ElicitResult(action="accept", content={"approve": True})
            return reply

        server = StdioServerParameters(command=sys.executable, args=[
            "-m", "agents_memory_ledger.adapters.mcp", "--agent", "zcode", "--data-dir", str(data),
            "--approval-seconds", "1"])
        async with (stdio_client(server) as (read, write),
                    ClientSession(read, write, elicitation_callback=choose) as mcp):
            await mcp.initialize()

            async def call(turn, args, session_id="zcode-test"):
                meta = {"com.zcode/request-context": {"session_id": session_id, "turn_id": turn}}
                got = await mcp.call_tool("fact_store", args, meta=meta, read_timeout_seconds=60.0)
                return json.loads(got.content[0].text), got.is_error

            added, failed = await call("one", {"action": "add", "title": "Red umbrella",
                "content": UMBRELLA, "origin": "said"})
            assert not failed
            fact = added["fact_id"]
            delete = {"action": "forget", "fact_id": fact, "expect": added["revs"]}
            read_back = {"action": "get", "fact_ids": [fact]}
            denied, failed = await call("one", delete)
            assert failed and "not approved" in denied["error"]
            assert asked == [approvals.ASK_FORM]
            duplicate, failed = await call("one", delete)
            assert failed and "already requested" in duplicate["error"] and len(asked) == 1

            reply = types.ElicitResult(action="accept", content={"approve": False})
            denied, failed = await call("one", delete, session_id="another-zcode-session")
            assert failed and "not approved" in denied["error"] and len(asked) == 2
            assert (await call("one", read_back))[0]["count"] == 1

            reply = None
            pending = asyncio.create_task(call("two", delete))
            try:
                await asyncio.wait_for(prompt_opened.wait(), 8)
                expired, failed = await pending
                assert failed and "not approved" in expired["error"] and len(asked) == 3
            finally:
                late_reply.set()
                await pending
            duplicate, failed = await call("two", delete)
            assert failed and "already requested" in duplicate["error"] and len(asked) == 3
            assert (await call("two", read_back))[0]["count"] == 1

            reply = types.ElicitResult(action="accept", content={"approve": True})
            deleted, failed = await call("three", delete)
            assert not failed and "error" not in deleted and len(asked) == 4
            assert (await call("three", read_back))[0]["count"] == 0

    asyncio.run(session())
    log = (data / lifecycle.LOG).read_text(encoding="utf-8")
    assert log.count("approved tool=fact_store action=forget agent=zcode decided_by=user") == 1


def test_zcode_modern_form_refusal_is_final_for_the_approval_and_turn(data):
    """The protocol ZCode negotiates returns a form and a sealed state, not a legacy server request."""
    async def choose(_context, _request):
        pytest.fail("MCP 2026-07-28 must return input_required instead of calling back")

    async def session():
        server = StdioServerParameters(command=sys.executable, args=[
            "-m", "agents_memory_ledger.adapters.mcp", "--agent", "zcode", "--data-dir", str(data)])
        async with (stdio_client(server) as (read, write),
                    ClientSession(read, write, elicitation_callback=choose) as mcp):
            await mcp.discover()

            async def call(turn, args, state=None, reply=None):
                meta = {"session_id": "zcode-test", "turn_id": turn}
                return await mcp.call_tool("fact_store", args, meta=meta, allow_input_required=True,
                                           request_state=state, input_responses={"approve": reply} if reply else None,
                                           read_timeout_seconds=60.0)

            def text(result):
                return json.loads(result.content[0].text)

            added = text(await call("one", {"action": "add", "title": "Red umbrella",
                "content": UMBRELLA, "origin": "said"}))
            fact = added["fact_id"]
            delete = {"action": "forget", "fact_id": fact, "expect": added["revs"]}
            yes = types.ElicitResult(action="accept", content={"approve": True})
            for index, no in enumerate((types.ElicitResult(action="accept", content={"approve": False}),
                                        types.ElicitResult(action="decline"), types.ElicitResult(action="cancel"),
                                        types.ElicitResult(action="accept", content={}))):
                turn = f"refuse-{index}"
                first = await call(turn, delete)
                assert isinstance(first, types.InputRequiredResult)
                form = first.input_requests["approve"].params
                assert form.requested_schema == approvals.ASK_FORM
                assert form.message.endswith("\n\n" + ZCODE_APPROVAL_NOTE["zh"])
                refused = await call(turn, delete, first.request_state, no)
                assert refused.is_error and "not approved" in text(refused)["error"]
                repeat = await call(turn, delete)
                assert repeat.is_error and "already requested" in text(repeat)["error"]
                stale = await call(turn, delete, first.request_state, yes)
                assert stale.is_error and "not approved" in text(stale)["error"]
                assert text(await call(turn, {"action": "get", "fact_ids": [fact]}))["count"] == 1

            next_turn = await call("asked-again", delete)
            assert isinstance(next_turn, types.InputRequiredResult)
            done = await call("asked-again", delete, next_turn.request_state, yes)
            assert not done.is_error and "error" not in text(done)
            assert text(await call("asked-again", {"action": "get", "fact_ids": [fact]}))["count"] == 0

    data.mkdir(parents=True)
    (data / "memory.toml").write_text('[approvals]\nlanguage = "zh"\n', encoding="utf-8")  # ZCode's note speaks it too
    asyncio.run(session())
    log = (data / lifecycle.LOG).read_text(encoding="utf-8")
    assert log.count("approved tool=fact_store action=forget agent=zcode decided_by=user") == 1


def test_opencode_writes_go_unasked_once_its_permission_prompt_allowed_them(data):
    """OpenCode 2 names a call's session in _meta and accepts a form without a field unshown, so any client but Codex
    and Hermes is asked with one required yes/no field and approves only with yes. A write the OpenCode plugin got
    allowed in OpenCode's own permission prompt (or by its auto mode) is granted for that call of that session: it
    runs without a form, logged as the host's policy; the same call in another session is asked."""
    forms, answers = [], []

    async def choose(_context, request):
        forms.append(request.requested_schema)
        return answers.pop(0)

    async def session():
        server = StdioServerParameters(command=sys.executable, args=[
            "-m", "agents_memory_ledger.adapters.mcp", "--agent", "opencode", "--data-dir", str(data)])
        async with (stdio_client(server) as (read, write),
                    ClientSession(read, write, elicitation_callback=choose) as mcp):
            await mcp.initialize()

            async def call(chat, **args):
                result = await mcp.call_tool("fact_store", args, read_timeout_seconds=60.0,
                                             meta={approvals.OPENCODE_SESSION: chat})
                return json.loads(result.content[0].text), result.is_error

            added, _ = await call("ses-1", action="add", title="Red umbrella", content=UMBRELLA, origin="said")
            change = {"action": "change", "fact_id": added["fact_id"], "content": "The red umbrella is in the hallway.",
                      "expect": added["revs"]}
            answers.append(types.ElicitResult(action="accept", content={}))  # what OpenCode sends for a form unshown
            refused, failed = await call("ses-1", **change)
            assert failed and "not approved" in refused["error"] and forms == [approvals.ASK_FORM], refused
            plugin = {"agent": "opencode", "instance": "opencode-plugin"}  # as server.js says it after the prompt
            granted = client.call(client.find(data), "POST", "/v1/approvals/grant",
                                  {"tool": "fact_store", "args": change, "session_id": "ses-1"}, **plugin)
            assert granted == (200, {"granted": True}), granted
            answers.append(types.ElicitResult(action="decline"))
            elsewhere, failed = await call("ses-2", **change)  # the grant is ses-1's
            assert failed and "not approved" in elsewhere["error"] and len(forms) == 2
            done, failed = await call("ses-1", **change)
            assert not failed and done["status"] == "changed" and len(forms) == 2, done
            now = done["revs"]
            answers.append(types.ElicitResult(action="accept", content={adapter.APPROVE: True}))  # a person's yes
            attic = {**change, "content": "The red umbrella is in the attic.", "expect": now}
            yes, failed = await call("ses-1", **attic)
            assert not failed and yes["status"] == "changed" and len(forms) == 3, yes

    asyncio.run(session())
    log = (data / lifecycle.LOG).read_text(encoding="utf-8")
    assert log.count("decided_by=host_policy") == 1 and log.count("decided_by=user") == 1


def test_hermes_writes_go_unasked_while_its_session_asks_no_one(data):
    """Hermes' approval is the same form without a field, which it asks as a yes/no question. While its plugin says
    Hermes asks no one in the session (--yolo, /yolo, approvals off), a write of that session runs with nobody asked,
    and the log says the host's policy decided."""
    forms = []

    async def choose(_context, request):
        assert not any(note in request.message for note in ZCODE_APPROVAL_NOTE.values())
        forms.append(request.requested_schema)
        return types.ElicitResult(action="decline")

    async def session():
        server = StdioServerParameters(command=sys.executable, args=[
            "-m", "agents_memory_ledger.adapters.mcp", "--agent", "hermes", "--data-dir", str(data)])
        async with stdio_client(server) as (read, write), ClientSession(read, write, elicitation_callback=choose) as mcp:
            await mcp.initialize()

            async def call(**args):
                result = await mcp.call_tool("fact_store", {**args, adapter.SESSION: "chat-a"}, read_timeout_seconds=30.0)
                return json.loads(result.content[0].text), result.is_error

            added, _ = await call(action="add", title="Red umbrella", content=UMBRELLA, origin="said")
            change = {"action": "change", "fact_id": added["fact_id"], "content": "The red umbrella is in the hallway.",
                      "expect": added["revs"]}
            refused, failed = await call(**change)
            assert failed and "not approved" in refused["error"] and forms == [{"type": "object", "properties": {}}]
            plugin = {"agent": "hermes", "instance": "plugin"}
            grant = "d2" * 16
            native = {**change, "fact_id": float(added["fact_id"]),
                      "expect": {key: float(rev) for key, rev in added["revs"].items()}}
            said = client.call(client.find(data), "POST", f"/v1/approvals/grant/{grant}",
                               {"session_id": "chat-a", "tool": "fact_store", "args": native}, **plugin)
            assert said == (200, {"granted": True}), said
            assert (await call(**change))[1]  # session ID alone is insufficient
            done, failed = await call(**change, _memory_grant=grant)
            assert not failed and done["status"] == "changed" and len(forms) == 2, done

    asyncio.run(session())
    assert "decided_by=host_policy" in (data / lifecycle.LOG).read_text(encoding="utf-8")


def test_antigravity_expect_survives_a_text_only_argument_and_keeps_the_revision_guard(data):
    """A dynamic ID map can travel as one string through call_mcp_tool. Use real MCP and a temporary service."""
    prompts = []

    async def choose(_context, request):
        prompts.append(request.message)
        return types.ElicitResult(action="accept", content={"approve": True})

    async def session():
        server = StdioServerParameters(command=sys.executable, args=[
            "-m", "agents_memory_ledger.adapters.mcp", "--agent", "antigravity", "--data-dir", str(data)])
        async with stdio_client(server) as (read, write), ClientSession(
                read, write, elicitation_callback=choose) as mcp:
            await mcp.initialize()

            async def call(**args):
                result = await mcp.call_tool("fact_store", args, read_timeout_seconds=30.0)
                return json.loads(result.content[0].text)

            tools = {tool.name: tool.input_schema for tool in (await mcp.list_tools()).tools}
            field = tools["fact_store"]["properties"]["expect"]
            assert field["type"] == "string" and "JSON" in field["description"]
            added = await call(action="add", title="Red umbrella", content=UMBRELLA, origin="said")
            fact = added["fact_id"]
            rev = added["revs"][str(fact)]
            change = {"action": "change", "fact_id": float(fact), "content": "The red umbrella is in the hallway."}
            for bad in ("{}", "[]", "null", "broken", {}, f'{{"{fact}":{rev + 1},"{fact}":{rev}}}',
                        f'{{"{fact}":{rev}.0000000000000000001}}', f'{{"{fact}":{2**53}.0}}',
                        *[json.dumps({str(fact): x}) for x in (True, rev + 0.5, f"0{rev}", f"+{rev}", None)]):
                assert "expect" in (await call(**change, expect=bad))["error"], bad
            assert not prompts
            changed = await call(**change, expect=json.dumps(added["revs"]))
            assert changed["status"] == "changed" and len(prompts) == 1
            delete = {"action": "forget", "fact_id": fact}
            for old in (json.dumps(added["revs"]), {str(fact): float(rev)}, {str(fact): str(rev)},
                        json.dumps({str(fact): float(rev)}), json.dumps({str(fact): str(rev)})):
                assert f"read #{fact} again" in (await call(**delete, expect=old))["error"]
            assert len(prompts) == 1
            readback = (await call(action="get", fact_ids=[fact]))["facts"][0]
            assert readback["content"] == change["content"]
            current = {str(fact): readback["rev"]}
            assert "error" not in await call(**delete, expect=json.dumps(current))
            assert (await call(action="get", fact_ids=[fact]))["count"] == 0 and len(prompts) == 2

            a = await call(action="add", title="Red umbrella", content=UMBRELLA, origin="said")
            b = await call(action="add", title="Telescope", content="The telescope is in the attic.", origin="said")
            batch = {"action": "forget_many", "fact_ids": [a["fact_id"], b["fact_id"]]}
            missing = await call(**batch, expect=json.dumps(a["revs"]))
            assert f"read #{b['fact_id']} again" in missing["error"] and len(prompts) == 2
            both = await call(**batch, expect=json.dumps({**a["revs"], **b["revs"]}))
            assert sorted(both["forgotten"]) == sorted(batch["fact_ids"]) and len(prompts) == 3

    asyncio.run(session())


def test_protobuf_integer_fields_are_normalized_without_coercing_other_fields():
    args = {"fact_id": 1.0, "limit": 2.0, "from": [3.0], "fact_ids": [4.0, True, 2.25],
            "expect": {"4": 5.0, "6": False}, "probe": {"value": 7.0}, "content": 8.0}
    clean = adapter.whole(args)
    assert [type(x) for x in (clean["fact_id"], clean["limit"], clean["from"][0], clean["expect"]["4"])] == [int] * 4
    assert [type(v) for v in clean["fact_ids"]] == [int, bool, float]
    assert clean["expect"]["6"] is False and type(clean["probe"]["value"]) is type(clean["content"]) is float
    assert type(args["from"][0]) is float
    for field in ("limit", "fact_id", "from", "fact_ids", "expect"):
        value = float(2**53)
        bad = {"3": value} if field == "expect" else [value] if field in ("from", "fact_ids") else value
        with pytest.raises(ValueError):
            adapter.whole({field: bad})


@pytest.mark.skipif(sys.platform != "win32", reason="Windows confirmation subprocess")
def test_windows_confirmation_requires_yes_marker_and_denies_timeout(monkeypatch):
    context = modules.SimpleNamespace(session=modules.SimpleNamespace(client_capabilities=None))
    for code, stdout, wanted in [(1, b"", False), (0, b"", False), (1, b"approved", False), (0, b"approved", True)]:
        async def process(*a, **kw):
            return modules.SimpleNamespace(returncode=code, stdout=stdout)
        monkeypatch.setattr(adapter.anyio, "run_process", process)
        assert asyncio.run(adapter.confirm(context, "synthetic preview")) is wanted

    async def wait_for_user(*a, **kw):
        await adapter.anyio.sleep_forever()

    monkeypatch.setattr(adapter, "APPROVAL_TIMEOUT", 0.01)
    monkeypatch.setattr(adapter.anyio, "run_process", wait_for_user)
    assert not asyncio.run(adapter.confirm(context, "synthetic preview"))


@pytest.mark.skipif(sys.platform != "win32", reason="Codex uses cmd.exe on Windows")
def test_windows_command_hook_reaches_the_configured_data_directory(data):
    import subprocess

    special = data / "audit space & 90% complete"
    try:
        service = client.ensure(special)
        status, added = client.call(service, "POST", "/v1/tools/call", {"tool": "fact_store",
            "args": {"action": "add", "title": "Red umbrella", "content": UMBRELLA}}, agent="codex")
        assert status == 200 and added["result"]["status"] == "added"
        hook = install.codex_hooks(special)["UserPromptSubmit"]["command"]
        event = {"hook_event_name": "UserPromptSubmit", "session_id": "audit", "turn_id": "t", "prompt": ASK}
        done = subprocess.run(hook, shell=True, input=json.dumps(event).encode(), capture_output=True, timeout=15)
        assert done.returncode == 0 and UMBRELLA in json.loads(done.stdout)["hookSpecificOutput"]["additionalContext"]
    finally:
        client.stop(special)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows MessageBox")
@pytest.mark.parametrize("choice,expected", [(6, True), (7, False), (2, False), (0, False)])
def test_native_dialog_only_yes_emits_the_marker(monkeypatch, choice, expected):
    import ctypes
    import io

    written = io.BytesIO()
    monkeypatch.setattr(ctypes.windll.user32, "MessageBoxW", lambda *args: choice)
    monkeypatch.setattr(adapter.sys, "stdin", modules.SimpleNamespace(buffer=io.BytesIO(b"synthetic preview")))
    monkeypatch.setattr(adapter.sys, "stdout", modules.SimpleNamespace(buffer=written))
    with pytest.raises(SystemExit) as end:
        adapter.local_dialog()
    assert (end.value.code == 0) is expected and (written.getvalue() == b"approved") is expected
