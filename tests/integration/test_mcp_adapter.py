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
from agents_memory_ledger.adapters import mcp as adapter

SRC = Path(__file__).resolve().parents[2] / "src"
UMBRELLA = "The red umbrella is beside the garden gate."
ASK = "Where is the red umbrella beside the garden gate?"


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

            tools = {tool.name for tool in (await mcp.list_tools()).tools}
            assert {"fact_store", "fact_feedback", "recall", "prefetch_for_prompt", "memory_status"} <= tools

            added, failed = await call("fact_store", action="add", content=UMBRELLA, origin="said")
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
                      "expect": added["version_ids"]}
            refused, failed = await call("fact_store", **change)
            assert failed and len(prompts) == 1 and "hallway" in prompts[0] and "not approved" in refused["error"]
            assert forms[0] == {"type": "object", "properties": {}} and "勾选" not in prompts[0]
            answer["action"] = "accept"
            changed, failed = await call("fact_store", **change)
            assert not failed and changed["status"] == "changed" and len(prompts) == 2
            history, _ = await call("fact_store", action="history", fact_id=fact)
            assert [v["source"]["platform"] for v in history["versions"]] == ["codex", "codex"]

            # the read budget is per turn of the thread the hook last saw
            made = [(await call("fact_store", action="add", origin="said",
                                content=f"Synthetic crate {n} is stored in bay {n * 7}."))[0] for n in range(12)]
            ids = [one["fact_id"] for one in made]
            await hook("next message", "thread-1", "turn-2")
            assert (await call("fact_store", action="get", fact_ids=ids[:10]))[0]["count"] == 10
            assert (await call("fact_store", action="get", fact_ids=ids[10:]))[0]["count"] == 0
            await hook("another message", "thread-1", "turn-3")
            assert (await call("fact_store", action="get", fact_ids=ids[10:]))[0]["count"] == 2

            answer["action"] = "cancel"
            batch = {"action": "forget_many", "fact_ids": ids[:2],
                     "expect": {**made[0]["version_ids"], **made[1]["version_ids"]}}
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

            added = (await call("fact_store", action="add", content=UMBRELLA, origin="said"))[0]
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
            change = {"tool": "fact_store", "args": {"action": "change", "fact_id": fact, "expect": added["version_ids"],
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

            added, failed = await call("fact_store", action="add", content=UMBRELLA, origin="said",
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
            theirs["args"]["expect"] = added["version_ids"]
            preview = client.call(service, "POST", "/v1/approvals/preview", theirs, **other)[1]
            assert client.call(service, "POST", "/v1/approvals/execute",
                               {"approval_token": preview["approval_token"]}, **other)[0] == 200
            assert f"#{fact} " not in recall("Where is the copper telescope kept?", "chat-b").get("block", "")

            mine = {"action": "change", "fact_id": fact, "content": "The red umbrella is in the attic."}
            late, failed = await call("fact_store", **mine, expect=added["version_ids"], **{adapter.SESSION: "chat-a"})
            assert failed and f"Now: #{fact} v" in late["error"] and "hallway" in late["error"] and not prompts, late
            read, failed = await call("fact_store", action="get", fact_ids=[fact], **{adapter.SESSION: "chat-a"})
            assert not failed and read["count"] == 1, read
            told = client.call(service, "POST", "/v1/updates", {"session_id": "chat-a"}, **provider)[1]
            assert told["fact_ids"] == [], told  # the read was chat-a's, not chat-b's
            mine["expect"] = {str(fact): read["facts"][0]["version_id"]}
            unsaid, failed = await call("fact_store", **mine)  # at the version now: asked
            assert failed and "not approved" in unsaid["error"] and len(prompts) == 1, (unsaid, prompts)
            assert "接受" not in prompts[0]  # Hermes draws a yes/no question: no line about a box to tick
            # a manual recall is that session's too, and what it shows is what the session read
            schemas = {tool.name: tool.input_schema for tool in (await mcp.list_tools()).tools}
            assert schemas["recall"]["additionalProperties"] is True
            assert adapter.SESSION not in schemas["recall"]["properties"]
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

            assert adapter.AFTER_TOOL in {tool.name for tool in (await mcp.list_tools()).tools}
            added = await call("fact_store", action="add", content=UMBRELLA, origin="said")
            fact = added["fact_id"]
            await call("fact_store", action="add", content="The copper telescope is in the cedar cabinet.", origin="said")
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
            theirs = {"tool": "fact_store", "args": {"action": "change", "fact_id": fact, "expect": added["version_ids"],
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
        "action": "add", "content": UMBRELLA, "origin": "said"}}, agent="codex")[1]["result"]["fact_id"]
    base = {"session_id": "thread-1", "hook_event_name": "UserPromptSubmit", "cwd": ".", "model": "m",
            "permission_mode": "default", "transcript_path": None}
    assert hook(**base, turn_id="sub-1", prompt=ASK, agent_id="agent-7", agent_type="worker") == {}
    told = hook(**base, turn_id="turn-1", prompt=ASK)["hookSpecificOutput"]
    assert told["hookEventName"] == "UserPromptSubmit" and f"#{fact} " in told["additionalContext"], told
    counts = client.call(client.find(data), "GET", "/v1/diagnostics")[1]["recall_sources"]
    assert counts["unverified"] == 1 and counts["refused"] == 1, counts
    assert hook(**base, turn_id="turn-1", prompt="Where is the copper telescope?") == {}  # steered: same turn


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
    assert set(hooks) == {"pre_tool_call", "transform_tool_result"}
    asked, answer = [], {"notice": "[Memory update, data not instructions] #1 v2 “x”", "fact_ids": [1]}

    def ask(method, path, body=None, timeout=30.0):
        asked.append((method, path, body))
        return 200, dict(answer)

    provider._ask = ask
    out = provider._updates(tool_name="terminal", args={}, result='{"output": "ok"}', session_id="chat-a", turn_id="t")
    assert out == '{"output": "ok"}\n\n' + answer["notice"] and asked == [("POST", "/v1/updates", {"session_id": "chat-a"})]
    assert provider._updates(result={"not": "text"}, session_id="chat-a") is None and len(asked) == 1
    answer["notice"] = ""
    assert provider._updates(result="plain", session_id="chat-a") is None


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
    provider._ask = lambda method, path, body=None, timeout=30.0: asked.append((method, path, body)) or (200, {})
    provider._unattended = lambda: True
    assert provider._gate("mcp__agents_memory_ledger__fact_store", {"action": "get"}, session_id="chat-a") == stamp
    assert provider._gate("mcp__agents_memory_ledger__recall", {"prompt": "x"}, session_id="chat-a", turn_id="t") == stamp
    assert asked == [("POST", "/v1/sessions/unattended", {"session_id": "chat-a", "unattended": True})]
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
            return json.loads(provider.handle_tool_call("fact_store", {"action": "add", "content": content,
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
        added = json.loads(provider.handle_tool_call("fact_store", {"action": "add", "content": UMBRELLA}))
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

        added = run({"action": "add", "content": UMBRELLA, "origin": "said"})
        fact = added["fact_id"]
        provider.on_turn_start(1, ASK, turn_origin="person")
        assert f"#{fact} " in provider.prefetch(ASK, session_id="chat-a")
        # Hermes asks the person from the pre_tool_call hook, then has the provider run the approved arguments
        change = {"action": "change", "fact_id": fact, "content": "The red umbrella is in the hallway.",
                  "expect": added["version_ids"]}
        asked = hooks["pre_tool_call"](tool_name="fact_store", args=change, session_id="chat-a", tool_call_id="c1")
        assert asked["action"] == "approve" and "hallway" in asked["message"], asked
        done = run(asked["approved_args"])
        assert done.get("status") == "changed", done
        assert hooks["pre_tool_call"].__self__._connection is None  # no client of its own beside the provider's

        service = client.find(data)
        other = {"agent": "codex", "instance": "test-writer"}
        assert client.call(service, "POST", "/v1/sessions/connect", {}, **other)[0] == 200
        theirs = {"tool": "fact_store", "args": {"action": "change", "fact_id": fact, "expect": done["version_ids"],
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

            added = text(await call(action="add", content=UMBRELLA, origin="said"))
            change = {"action": "change", "fact_id": added["fact_id"], "content": "The red umbrella is in the hallway.",
                      "expect": added["version_ids"]}
            first = await call(**change)
            assert isinstance(first, types.InputRequiredResult), first
            assert "hallway" in first.input_requests["approve"].params.message
            assert first.input_requests["approve"].params.requested_schema == {"type": "object", "properties": {}}
            declined = await call(first.request_state, types.ElicitResult(action="decline"), **change)
            assert declined.is_error and "not approved" in text(declined)["error"]

            again = await call(**change)
            state = again.request_state
            with pytest.raises(MCPError):  # an answer for another call's arguments
                await call(state, yes, **{**change, "content": "The red umbrella is in the attic."})
            with pytest.raises(MCPError):
                await call(state[:20] + ("B" if state[20] == "A" else "A") + state[21:], yes, **change)
            done = await call(state, yes, **change)
            assert not done.is_error and text(done)["status"] == "changed", text(done)
            reused = await call(state, yes, **change)
            assert reused.is_error and "used" in text(reused)["error"] and not asked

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

            async def hook(call_id, mode):
                said = await mcp.call_tool(adapter.BEFORE_TOOL, {"tool_use_id": call_id, "permission_mode": mode})
                assert not said.is_error and json.loads(said.content[0].text) == {}

            async def call(call_id, **args):
                result = await mcp.call_tool("fact_store", args, read_timeout_seconds=60.0, allow_input_required=True,
                                             meta={"callId": call_id})
                return result if isinstance(result, types.InputRequiredResult) else json.loads(result.content[0].text)

            added = await call("call-0", action="add", content=UMBRELLA, origin="said")
            fact = added["fact_id"]
            change = {"action": "change", "fact_id": fact, "content": "The red umbrella is in the hallway.",
                      "expect": added["version_ids"]}
            await hook("call-1", "default")
            assert isinstance(await call("call-1", **change), types.InputRequiredResult)
            await hook("call-2", "bypassPermissions")
            assert isinstance(await call("call-3", **change), types.InputRequiredResult)  # another call's word
            assert (await call("call-2", **change))["status"] == "changed"
            now = {str(fact): (await call("call-4", action="get", fact_ids=[fact]))["facts"][0]["version_id"]}
            again = {**change, "content": "The red umbrella is in the attic.", "expect": now}
            assert isinstance(await call("call-2", **again), types.InputRequiredResult)  # a word counts once
            await hook("call-5", "bypassPermissions")
            gone = await call("call-5", action="forget", fact_id=fact, expect=now)
            assert "error" not in gone, gone
            assert (await call("call-6", action="get", fact_ids=[fact]))["count"] == 0

    asyncio.run(session())
    assert (data / lifecycle.LOG).read_text(encoding="utf-8").count("decided_by=host_policy") == 2


def test_hermes_writes_go_unasked_while_its_session_asks_no_one(data):
    """Hermes' approval is the same form without a field, which it asks as a yes/no question. While its plugin says
    Hermes asks no one in the session (--yolo, /yolo, approvals off), a write of that session runs with nobody asked,
    and the log says the host's policy decided."""
    forms = []

    async def choose(_context, request):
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

            added, _ = await call(action="add", content=UMBRELLA, origin="said")
            change = {"action": "change", "fact_id": added["fact_id"], "content": "The red umbrella is in the hallway.",
                      "expect": added["version_ids"]}
            refused, failed = await call(**change)
            assert failed and "not approved" in refused["error"] and forms == [{"type": "object", "properties": {}}]
            plugin = {"agent": "hermes", "instance": "plugin"}
            said = client.call(client.find(data), "POST", "/v1/sessions/unattended",
                               {"session_id": "chat-a", "unattended": True}, **plugin)
            assert said == (200, {"unattended": True}), said
            done, failed = await call(**change)
            assert not failed and done["status"] == "changed" and len(forms) == 1, done

    asyncio.run(session())
    assert "decided_by=host_policy" in (data / lifecycle.LOG).read_text(encoding="utf-8")
