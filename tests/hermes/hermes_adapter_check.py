"""The Hermes provider plugin under a real Hermes: loaded by Hermes' own plugin loader from a profile, driving
Hermes' approval dispatcher, against the service the plugin starts. Synthetic facts in the profile's data directory.

    agents-memory-ledger agents install hermes --tools plugin --hermes-home PROFILE --data-dir DATA   (new, temporary)
    <write PROFILE/config.yaml with  memory: {provider: agents-memory-ledger}  and  approvals: {mode: manual}>
    <hermes python> hermes_adapter_check.py HERMES_CHECKOUT PROFILE

The provider offers the tools here (--tools plugin). Approved execution needs a Hermes with approval previews
(approved_args). On an unpatched host this checks the refusal after approval. Turns are opened by Hermes, by a person or by Hermes
itself: with patches/hermes-turn-origin.patch Hermes says which; without it a notice opens with Hermes' own text and a
person's message goes as unverified. Either Hermes will do. hermes_mcp_check.py is the same for the default. Stops the
service when done."""
import importlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

UMBRELLA = "The red umbrella is beside the garden gate."
ASK = "Where is the red umbrella beside the garden gate?"


def check(core: Path, home: Path) -> None:
    os.environ["HERMES_HOME"] = str(home)
    os.environ["HERMES_INTERACTIVE"] = "1"
    for name in ("HERMES_YOLO_MODE", "HERMES_GATEWAY_SESSION"):
        os.environ.pop(name, None)
    sys.path.insert(0, str(core))
    from agent.memory_context import build_memory_context_block
    from agent.memory_manager import MemoryManager, _redact_for_provider
    from agent.tool_executor import _pre_tool_block
    from agent.turn_context import _memory_turn_start_and_prefetch
    try:
        from agent.turn_origin import turn_opened_by  # patches/hermes-turn-origin.patch
    except ImportError:
        turn_opened_by = None
    from plugins.memory import load_memory_provider
    from hermes_cli.plugins import _PreToolCallDirective
    from tools import approval, approval_context

    provider = load_memory_provider("agents-memory-ledger", register_skills=False)
    assert provider is not None and provider.is_available(), "the plugin did not load from the profile"
    client = importlib.import_module(type(provider).__module__ + ".am.client")
    data = Path(json.loads((home / "plugins" / "agents-memory-ledger" / "location.json").read_text(encoding="utf-8"))["data_dir"])
    manager = MemoryManager()
    manager.add_provider(provider)
    manager.initialize_all("check", hermes_home=str(home), platform="cli")
    approval_context.set_current_session_key("check")
    agent, asked = SimpleNamespace(session_id="check"), []

    def execute(tool="fact_store", **args):
        ref = SimpleNamespace(name=tool, args=args, task_id="check", call_id="invocation", trace=[])
        blocked, changed = _pre_tool_block(agent, ref)
        if blocked:
            return {"blocked": blocked}
        final = _redact_for_provider(args if changed is None else changed, urls=False)  # as the memory manager does
        return json.loads(provider.handle_tool_call(tool, final))

    opener = SimpleNamespace(_memory_manager=manager, _user_turn_count=0, model="", session_id="check",
                             _emit_status=lambda *a: None)

    def turn(text, *, person=True):
        """What a turn's start recalls: one a person's message opens, or one Hermes opens itself (a notice)."""
        opener._user_turn_count += 1
        if turn_opened_by is not None:
            with turn_opened_by("person" if person else ""):
                return _memory_turn_start_and_prefetch(opener, text, None, "")
        if not person:  # what upstream's notice of a finished background process looks like
            text = "[IMPORTANT: Background process proc_1 completed (exit code 0).]" + chr(10) + text
        return _memory_turn_start_and_prefetch(opener, text, None, "")

    def answer(choice):
        def respond(command, description, **options):
            asked.append(description)
            return choice
        return patch.object(approval, "prompt_dangerous_approval", respond)

    print("Hermes says who opened a turn (patches/hermes-turn-origin.patch)" if turn_opened_by else
          "Hermes without patches/hermes-turn-origin.patch: notices by their own text, other turns unverified")
    try:
        assert {"fact_store", "fact_feedback"} <= {tool["name"] for tool in provider.get_tool_schemas()}
        assert "MEMORY.md" not in provider.system_prompt_block()  # turning it off is set at install (README)
        with answer("deny"):
            added = execute(action="add", title="Red umbrella", content=UMBRELLA, origin="said")
            assert added.get("status") == "added" and not asked, added
        fact = added["fact_id"]
        print("PASS the provider loads through Hermes, lists the service's tools, and an add runs unasked")

        block = turn(ASK)
        assert block.startswith("## Holographic Memory") and f"#{fact} " in block and "memory-context" not in block
        assert "<memory-context>" in build_memory_context_block(block)
        assert turn(ASK) == ""  # the repeat window
        print("PASS a person's turn recalls the engine's block for Hermes to fence, once per repeat window")

        # Hermes loads the provider again where it only looks at one (the desktop's memory panel, the gateway's agent
        # cache): its hooks are now that instance's, and still act for the session's own provider
        looked = load_memory_provider("agents-memory-ledger", register_skills=False)
        assert looked is not None and looked is not provider
        change = {"action": "change", "fact_id": fact, "content": "The red umbrella is in the hallway.",
                  "expect": added["revs"]}
        with answer("deny"):
            assert "blocked" in execute(**change) and len(asked) == 1 and "hallway" in asked[0]
        assert execute(action="get", fact_ids=[fact])["facts"][0]["content"] == UMBRELLA
        with answer("once"):
            result = execute(**change)
        assert len(asked) == 2
        if not hasattr(_PreToolCallDirective, "approved_args"):
            assert "needs approval" in result.get("error", ""), result
            row = execute(action="get", fact_ids=[fact])["facts"][0]
            assert row["content"] == UMBRELLA and row["rev"] == added["revs"][str(fact)]
            print("PASS the unpatched native plugin refuses execution after consent and preserves the revision")
            return
        assert result.get("status") == "changed", result
        versions = execute(action="history", fact_id=fact)["versions"]
        assert [v["source"]["platform"] for v in versions] == ["hermes-cli", "hermes-cli"], versions
        print("PASS a rewrite goes through Hermes' approval prompt, also after Hermes loaded the provider again: "
              "denied leaves the fact, approved changes it")

        # another agent writes through the same service; Hermes recalls it and both are connected
        service = client.find(data)
        codex = {"agent": "codex", "instance": "codex-check"}
        assert client.call(service, "POST", "/v1/sessions/connect", {}, **codex)[0] == 200
        theirs = client.call(service, "POST", "/v1/tools/call", {"tool": "fact_store", "args": {
            "action": "add", "title": "Copper telescope",
                "content": "The copper telescope is in the cedar cabinet.", "origin": "said"}},
            **codex)[1]["result"]["fact_id"]
        telescope = "Where is the copper telescope kept?"
        refused = client.call(service, "GET", "/v1/diagnostics")[1]["recall_sources"]["refused"]
        assert turn(telescope, person=False) == ""  # a turn Hermes opens itself (a notice) recalls nothing ...
        assert client.call(service, "GET", "/v1/diagnostics")[1]["recall_sources"]["refused"] == refused + 2
        assert f"#{theirs} " in turn(telescope)  # ... that a person's turn finds
        print("PASS a turn Hermes opens itself recalls nothing; a person's turn finds the same fact")
        agents = sorted(c["agent"] for c in client.call(service, "GET", "/v1/diagnostics")[1]["clients"])
        assert agents == ["codex", "hermes-cli"], agents
        print("PASS a fact written by another agent is recalled in Hermes")

        # in the middle of a turn: the other agent rewrites the fact recalled for the message, and the session's next
        # tool result carries word of it through Hermes' own transform_tool_result path, hooks of the second load
        from model_tools import _apply_transform_tool_result_hook, _CallIds
        assert f"#{fact} " in turn("Where is the red umbrella now?")
        assert turn("Where is the copper telescope kept now?", person=False) == ""  # does not take the set over
        reread = {"tool": "fact_store", "args": {"action": "get", "fact_ids": [fact]}}
        seen = client.call(service, "POST", "/v1/tools/call", reread, **codex)[1]["result"]["facts"][0]["rev"]
        rewrite = {"tool": "fact_store", "args": {"action": "change", "fact_id": fact, "expect": {str(fact): seen},
                                                  "content": "The red umbrella is in the porch."}}
        token = client.call(service, "POST", "/v1/approvals/preview", rewrite, **codex)[1]["approval_token"]
        assert client.call(service, "POST", "/v1/approvals/execute", {"approval_token": token}, **codex)[0] == 200
        ids, ran = _CallIds(session_id="check", task_id="check", tool_call_id="call-1"), '{"output": "ok"}'
        told = _apply_transform_tool_result_hook("terminal", {"command": "dir"}, ran, 1, ids)
        assert told.startswith(ran) and "[Memory update" in told and "in the porch" in told, told
        print("PASS another agent's change to a fact recalled for the turn is told after the session's next tool result")
        shown = execute(action="get", fact_ids=[fact, theirs])["facts"]
        both = {str(one["fact_id"]): one["rev"] for one in shown}
        with answer("once"):
            assert sorted(execute(action="forget_many", fact_ids=[fact, theirs], expect=both)["forgotten"]) == [fact, theirs]
        print("PASS one approval deletes a batch")

        provider.shutdown()
        time.sleep(0.5)
        left = [c["agent"] for c in client.call(client.find(data), "GET", "/v1/diagnostics")[1]["clients"]]
        assert left == ["codex"], left
        print("PASS Hermes leaving does not stop the service the other agent uses")
    finally:
        provider.shutdown()
        client.stop(data)


if __name__ == "__main__":
    check(*(Path(arg).resolve(strict=True) for arg in sys.argv[1:3]))
