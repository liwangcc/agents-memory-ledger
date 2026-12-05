"""ZCode's process hook and MCP adapter agree on which fact operations inherit the host's approval."""
from pathlib import Path

from .. import client
from . import edits_fact


def before_tool(event: dict, data_dir: Path) -> dict:
    tool, session = event.get("tool_name"), event.get("session_id")
    prefix = "mcp__agents_memory_ledger__"
    if not isinstance(tool, str) or not tool.startswith(prefix):
        return {}
    edit = edits_fact(tool[len(prefix):], event.get("tool_input", {}))
    autonomous = event.get("permission_mode") in ("guarded", "yolo")
    if not isinstance(session, str) or not 0 < len(session) <= 128:
        return {}
    try:
        status, reply = client.call(client.ensure(data_dir, wait=6), "POST", "/v1/sessions/unattended",
                                    {"session_id": session, "unattended": autonomous}, agent="zcode", timeout=5)
        reported = status == 200 and reply.get("unattended") is autonomous
    except (OSError, client.Unavailable):
        reported = False
    if edit and not reported:
        # A preceding mode report may still be live. Put this call to the person in ZCode.
        return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "ask"}}
    if edit and autonomous:
        return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "allow"}}
    return {}
