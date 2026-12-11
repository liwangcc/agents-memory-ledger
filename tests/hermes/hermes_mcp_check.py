"""Hermes with the memory tools from the MCP server, under a real Hermes that has no approval patch: the provider
plugin recalls, Hermes' own MCP client runs the tools, and a write the service asks about is put to the person by
Hermes' elicitation handler. Synthetic facts in the profile's data directory; a scripted answer for the person.

    agents-memory-ledger agents install hermes --hermes-home PROFILE --data-dir DATA      (PROFILE and DATA: new, temporary)
    <write PROFILE/config.yaml with  memory: {provider: agents-memory-ledger}  and the lines of DATA/hermes-mcp-server.yaml>
    <hermes python> hermes_mcp_check.py HERMES_CHECKOUT PROFILE

Any Hermes with MCP elicitation will do; upstream is the point. Turns are opened as Hermes opens them
(agent.turn_context). Upstream does not say who opened a turn: a notice of its own (its own text opens it) recalls
nothing, a person's message goes as unverified and is recalled for by default. Stops the service when done."""
import importlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

UMBRELLA = "The red umbrella is beside the garden gate."
ASK = "Where is the red umbrella beside the garden gate?"


def check(core: Path, home: Path) -> None:
    os.environ["HERMES_HOME"] = str(home)
    os.environ["HERMES_INTERACTIVE"] = "1"
    for name in ("HERMES_YOLO_MODE", "HERMES_GATEWAY_SESSION"):
        os.environ.pop(name, None)
    sys.path.insert(0, str(core))
    from hermes_cli.plugins import _dispatch_pre_tool_call_hooks
    from plugins.memory import load_memory_provider
    from tools.mcp_elicitation_form import bound_form_asker
    from tools.mcp_tool_discovery import discover_mcp_tools
    try:
        from tools.mcp.runtime import shutdown_mcp_servers
    except ImportError:  # Hermes before tools.mcp.runtime
        from tools.mcp_tool_lifecycle import shutdown_mcp_servers
    from tools.registry import registry

    provider = load_memory_provider("agents-memory-ledger", register_skills=False)
    assert provider is not None and provider.is_available(), "the plugin did not load from the profile"
    client = importlib.import_module(type(provider).__module__ + ".am.client")
    data = Path(json.loads((home / "plugins" / "agents-memory-ledger" / "location.json").read_text(encoding="utf-8"))["data_dir"])
    provider.initialize("chat-1", hermes_home=str(home), platform="cli")
    asked = []

    def plain(value):
        """The adapter's own answer: Hermes wraps what an MCP tool returned, text inside text."""
        while isinstance(value, str):
            try:
                value = json.loads(value)
            except ValueError:
                return value
        if isinstance(value, dict) and len(value) == 1 and next(iter(value)) in ("result", "error", "content", "text"):
            inner = plain(next(iter(value.values())))
            return inner if isinstance(inner, dict) else value
        return value

    def execute(answer="No", chat="chat-1", **args):
        def person(questions):
            asked.append(questions[0]["question"])
            return {"outcome": "submitted", "answers": {"q0": answer}}

        # as Hermes' tool executor: the plugins' pre_tool_call hooks with the calling agent's session, whose
        # "modify" becomes the arguments; then the turn's question prompt is bound and the tool runs
        blocked, changed = _dispatch_pre_tool_call_hooks(store, args, session_id=chat)
        assert blocked is None, blocked
        with bound_form_asker(person):
            return plain(registry.dispatch(store, args if changed is None else changed))

    try:
        assert provider.get_tool_schemas() == [], "with the tools by MCP the provider offers none"
        block = provider.system_prompt_block()
        assert "MEMORY.md" not in block and "mcp__agents_memory_ledger__fact_store" in block, block[-300:]
        names = discover_mcp_tools()
        store = "mcp__agents_memory_ledger__fact_store"
        assert store in names and "mcp__agents_memory_ledger__recall" in names, names
        assert not any(name.endswith("prefetch_for_prompt") for name in names), names  # the provider recalls here
        added = execute(action="add", title="Red umbrella", content=UMBRELLA, origin="said")
        assert added.get("status") == "added" and not asked, added
        fact = added["fact_id"]
        print("PASS the provider offers no tools and names Hermes' own; Hermes' MCP client lists them; an add runs unasked")

        from agent.memory_manager import MemoryManager
        from agent.turn_context import _memory_turn_start_and_prefetch
        manager = MemoryManager()
        manager.add_provider(provider)
        opener = SimpleNamespace(_memory_manager=manager, _user_turn_count=1, model="", session_id="chat-1",
                                 _emit_status=lambda *a: None)
        def refused():
            return client.call(client.find(data), "GET", "/v1/diagnostics")[1]["recall_sources"]["refused"]

        before = refused()
        notice = "[IMPORTANT: Background process proc_9 completed (exit code 0).]" + chr(10) + ASK
        assert _memory_turn_start_and_prefetch(opener, notice, None, "") == ""
        assert refused() == before + 2  # its turn start and its recall reached the service and were refused
        print("PASS a notice upstream Hermes opens a turn with itself recalls nothing")
        recalled = _memory_turn_start_and_prefetch(opener, ASK, None, "")  # a person's message: unverified
        assert recalled.startswith("## Holographic Memory") and f"#{fact} " in recalled, recalled
        recall_tool = "mcp__agents_memory_ledger__recall"
        health_tool = "mcp__agents_memory_ledger__memory_status"
        blocked, args = _dispatch_pre_tool_call_hooks(recall_tool, {"prompt": ASK}, session_id="manual")
        assert blocked is None and args is not None
        manual = plain(registry.dispatch(recall_tool, args))
        assert manual.get("count") == 1, manual
        blocked, args = _dispatch_pre_tool_call_hooks(health_tool, {}, session_id="manual")
        assert blocked is None and plain(registry.dispatch(health_tool, args or {})).get("ok") is True
        print("PASS the provider recalls before a turn; manual recall and status work through Hermes' MCP client")

        change = {"action": "change", "fact_id": fact, "content": "The red umbrella is in the hallway.",
                  "expect": added["revs"]}
        refused = execute("No", **change)
        assert "not approved" in str(refused) and len(asked) == 1 and "hallway" in asked[0] and UMBRELLA in asked[0], refused
        assert execute(action="get", fact_ids=[fact])["facts"][0]["content"] == UMBRELLA
        assert execute("Yes", **change).get("status") == "changed" and len(asked) == 2
        versions = execute(action="history", fact_id=fact)["versions"]
        assert [v["source"]["platform"] for v in versions] == ["hermes", "hermes"], versions
        print("PASS a rewrite is put to the person by Hermes' elicitation: No leaves the fact, Yes changes it")

        # Hermes on /yolo for this session asks no one, and neither does the memory service: its plugin says so beside
        # the call, by Hermes' own check (tools.approval.is_approval_bypass_active). Off again, the write is asked.
        from tools.approval import disable_session_yolo, enable_session_yolo
        from tools.approval_context import reset_current_session_key, set_current_session_key

        def version():
            return {str(fact): execute(action="get", fact_ids=[fact])["facts"][0]["rev"]}

        bound = set_current_session_key("chat-1")
        enable_session_yolo("chat-1")
        try:
            unasked = execute("No", action="change", fact_id=fact, content="The red umbrella is on the porch.",
                              expect=version())
            assert unasked.get("status") == "changed" and len(asked) == 2, (unasked, asked)
        finally:
            disable_session_yolo("chat-1")
            reset_current_session_key(bound)
        again = execute("No", action="change", fact_id=fact, content="The red umbrella is in the shed.", expect=version())
        assert "not approved" in str(again) and len(asked) == 3, again
        print("PASS on /yolo a rewrite runs with nobody asked, as Hermes' own gates do; off again, it is asked")

        # another agent rewrites the fact; a rewrite of Hermes' that gives no version is refused before anyone is
        # asked and shown the fact as it is now, with its version; giving that version, it is asked once and written
        service = client.find(data)
        codex = {"agent": "codex", "instance": "codex-check"}
        assert client.call(service, "POST", "/v1/sessions/connect", {}, **codex)[0] == 200

        def theirs(content):
            """The other agent rewrites the fact, at the version it reads just before."""
            read = {"tool": "fact_store", "session_id": "codex-1", "args": {"action": "get", "fact_ids": [fact]}}
            seen = client.call(service, "POST", "/v1/tools/call", read, **codex)[1]["result"]["facts"][0]["rev"]
            write = {"tool": "fact_store", "session_id": "codex-1", "args": {
                "action": "change", "fact_id": fact, "content": content, "expect": {str(fact): seen}}}
            token = client.call(service, "POST", "/v1/approvals/preview", write, **codex)[1]["approval_token"]
            assert client.call(service, "POST", "/v1/approvals/execute", {"approval_token": token}, **codex)[0] == 200

        theirs("The red umbrella is in the car.")
        bare = execute("Yes", action="change", fact_id=fact, content="The red umbrella is in the attic.")
        assert "last-read rev" in str(bare) and "in the car." not in str(bare) and len(asked) == 3, bare
        now = execute(action="get", fact_ids=[fact])["facts"][0]
        assert now["content"] == "The red umbrella is in the car."
        merged = execute("Yes", action="change", fact_id=fact, content="The red umbrella is in the car, not the attic.",
                         expect={str(fact): now["rev"]})
        assert merged.get("status") == "changed" and len(asked) == 4, merged
        print("PASS missing revision refused; explicit reread and approval accepted")

        # two sessions of this Hermes at once: the other agent rewrites the fact chat-1 recalled, and then chat-2 has
        # a turn about something else. The service's guess for a call that names no session is now chat-2; the hook
        # says the call is chat-1's, so chat-1 has read the change and is not told it again.
        theirs("The red umbrella is in the shed.")
        second = {"agent": "hermes", "instance": "hermes-chat-2"}
        assert client.call(service, "POST", "/v1/sessions/connect", {}, **second)[0] == 200
        elsewhere = client.call(service, "POST", "/v1/recall", {
            "source": "person", "prompt": "Where is the copper telescope kept?", "session_id": "chat-2"}, **second)
        assert elsewhere[0] == 200 and f"#{fact} " not in elsewhere[1].get("block", "")
        assert execute(chat="chat-1", action="get", fact_ids=[fact])["facts"][0]["content"] == "The red umbrella is in the shed."
        told = client.call(service, "POST", "/v1/updates", {"session_id": "chat-1"}, **second)[1]
        assert told["fact_ids"] == [], told
        assert client.call(service, "DELETE", "/v1/sessions/hermes-chat-2", agent="hermes")[0] == 200
        print("PASS with two sessions at once a read counts for its own session, whichever recalled last")

        # the version in the request (expect): Hermes reads the fact's version_id, the other agent rewrites it; a
        # rewrite giving the old version is refused unasked and shows the fact as it is now, with its version
        seen = execute(chat="chat-1", action="get", fact_ids=[fact])["facts"][0]["rev"]
        theirs("The red umbrella is in the boot.")
        old = execute("Yes", chat="chat-1", action="change", fact_id=fact, content="The red umbrella is in the garage.",
                      expect={str(fact): seen})
        assert "last-read rev" in str(old) and "in the boot." not in str(old) and len(asked) == 4
        now = execute(chat="chat-1", action="get", fact_ids=[fact])["facts"][0]
        assert now["rev"] != seen and now["content"] == "The red umbrella is in the boot."
        versioned = execute("Yes", chat="chat-1", action="change", fact_id=fact,
                            content="The red umbrella is in the boot, not the garage.", expect={str(fact): now["rev"]})
        assert versioned.get("status") == "changed" and str(fact) in versioned["revs"] and len(asked) == 5, versioned
        print("PASS stale revision refused; explicit reread and approval accepted")

        # in the middle of a turn: the fact recalled for chat-1's message is rewritten by the other agent, and the
        # next tool result of chat-1 carries word of it, through Hermes' own transform_tool_result path, once
        from model_tools import _apply_transform_tool_result_hook, _CallIds
        assert f"#{fact} " in _memory_turn_start_and_prefetch(opener, "Where is the red umbrella now?", None, "")
        theirs("The red umbrella is in the porch.")
        ids, ran = _CallIds(session_id="chat-1", task_id="check", tool_call_id="call-1"), '{"output": "ok"}'
        result = _apply_transform_tool_result_hook("terminal", {"command": "dir"}, ran, 1, ids)
        assert result.startswith(ran) and "[Memory update" in result and "in the porch" in result, result
        assert _apply_transform_tool_result_hook("terminal", {"command": "dir"}, ran, 1, ids) == ran
        print("PASS a change to a fact recalled for the turn's message is told after the next tool result, once")

        shutdown_mcp_servers()
        provider.shutdown()
        time.sleep(0.5)
        left = [c["agent"] for c in client.call(client.find(data), "GET", "/v1/diagnostics")[1]["clients"]]
        assert left == ["codex"], left
        print("PASS Hermes leaving does not stop the service the other agent uses")
    finally:
        shutdown_mcp_servers()
        provider.shutdown()
        client.stop(data)


if __name__ == "__main__":
    check(*(Path(arg).resolve(strict=True) for arg in sys.argv[1:3]))
