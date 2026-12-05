"""The OpenCode plugin as installed, run by Node beside a stand-in for OpenCode 2's plugin context
(opencode_plugin_check.mjs), against the service of a temporary data directory. Synthetic facts."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from agents_memory_ledger import client
from agents_memory_ledger.adapters import install

SRC = Path(__file__).resolve().parents[2] / "src"
CHECK = Path(__file__).with_name("opencode_plugin_check.mjs")
NODE = shutil.which("node")
UMBRELLA = "The red umbrella is beside the garden gate."
ASK = "Where is the red umbrella beside the garden gate?"


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(SRC))
    data = tmp_path / "data"
    yield data
    client.stop(data)


@pytest.mark.skipif(NODE is None, reason="Node runs the OpenCode plugin here")
def test_the_opencode_plugin_recalls_asks_through_opencode_and_tells_of_changes(data, tmp_path):
    """It registers the MCP server with the tools by name; recalls for a person's prompt into the session's
    instructions and for no subagent's task; puts a rewrite to OpenCode's permission prompt with the change in words
    and no "always allow", and grants the allowed call (not a rejected one, not a read) to the MCP server, once; and
    after a tool, adds word of a fact changed elsewhere to the result, once."""
    service = client.ensure(data)
    fact = client.call(service, "POST", "/v1/tools/call", {"tool": "fact_store", "args": {
        "action": "add", "title": "Red umbrella", "content": UMBRELLA, "origin": "said"}}, agent="codex")[1]["result"]
    change = {"action": "change", "fact_id": fact["fact_id"], "content": "The red umbrella is in the hallway.",
              "expect": fact["version_ids"]}
    attic = {**change, "content": "The red umbrella is in the attic."}
    home = tmp_path / "opencode"
    install.install_opencode(data, home)

    def check(phase):
        environ = {**os.environ, "ASK": ASK, "CHANGE": json.dumps(change), "OTHER": attic["content"]}
        ran = subprocess.run([NODE, str(CHECK), str(home / "plugins" / install.PLUGIN / "server.js"), phase],
                             capture_output=True, timeout=60, env=environ)
        assert ran.returncode == 0, ran.stderr.decode("utf-8", "replace")
        return json.loads(ran.stdout)

    turn = check("turn")
    assert turn["servers"] == {"agents_memory_ledger": {"type": "local", "codemode": False, "command": [
        sys.executable, "-m", "agents_memory_ledger.adapters.mcp", "--agent", "opencode", "--data-dir", str(data)]}}
    assert [(put["sessionID"], put["key"]) for put in turn["puts"]] == [("ses-1", "agents-memory-ledger")]
    assert f"#{fact['fact_id']} " in turn["puts"][0]["value"]
    assert [p["action"] for p in turn["prompts"]] == ["agents_memory_ledger"] * 2 and turn["rejected"] is True
    assert "hallway" in turn["prompts"][0]["message"] and turn["prompts"][0]["save"] is None

    mcp = {"agent": "opencode", "instance": "opencode-mcp"}

    def asks(args):
        status, preview = client.call(service, "POST", "/v1/approvals/preview",
                                      {"tool": "fact_store", "args": args, "session_id": "ses-1"}, **mcp)
        assert status == 200 and preview["required"], preview
        return preview.get("ask", True)

    assert asks(change) is False and asks(change) is True and asks(attic) is True

    hermes = {"agent": "hermes", "instance": "hermes-1"}
    preview = client.call(service, "POST", "/v1/approvals/preview",
                          {"tool": "fact_store", "args": change, "session_id": "chat-a"}, **hermes)[1]
    assert client.call(service, "POST", "/v1/approvals/execute",
                       {"approval_token": preview["approval_token"]}, **hermes)[0] == 200
    after = check("after")
    told = [part["text"] for part in after["after"]["content"]]
    assert told[0] == "ok" and "in the hallway" in told[1] and after["failed"] is False, after
    assert check("after")["after"]["content"] == [{"type": "text", "text": "ok"}]
