"""The DeepSeek Harness plugin as installed, run by Node beside a stand-in for dsh 0.2.2's Cordis context
(dsh_plugin_check.mjs), against the service of a temporary data directory. Synthetic facts."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from agents_memory_ledger import client
from agents_memory_ledger.adapters import install

SRC = Path(__file__).resolve().parents[2] / "src"
CHECK = Path(__file__).with_name("dsh_plugin_check.mjs")
NOT_APPROVED = "The shared memory operation was not approved. Do not retry."
NODE = shutil.which("node")
UMBRELLA = "The red umbrella is beside the garden gate."
ASK = "Where is the red umbrella beside the garden gate?"
PLACES = {"HALLWAY": "The red umbrella is in the hallway.", "GARAGE": "The red umbrella is in the garage.",
          "ATTIC": "The red umbrella is in the attic."}
CELLAR = "The red umbrella is in the cellar."


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(SRC))
    data = tmp_path / "data"
    yield data
    client.stop(data)


@pytest.mark.skipif(NODE is None, reason="Node runs the DeepSeek Harness plugin here")
def test_the_dsh_plugin_recalls_asks_through_dsh_and_tells_of_changes(data, tmp_path):
    """It recalls for a message before the step and adds the block after the step's messages, as a user-role context
    message; nothing for a subagent's task. It runs the memory tools that keep a session's state itself, under the
    session that called, though another session's message came last: a rewrite goes to dsh's approval with the change
    in words; allowed, it runs; refused, it is denied and nothing runs; under policy never it runs unasked. A read and
    the recall tool ask nothing; another tool is dsh's to run. The session that wrote is not told of its own change,
    the other one is; after a tool, word of a fact changed elsewhere joins the added context, once."""
    service = client.ensure(data)
    fact = client.call(service, "POST", "/v1/tools/call", {"tool": "fact_store", "args": {
        "action": "add", "title": "Red umbrella", "content": UMBRELLA, "origin": "said"}}, agent="codex")[1]["result"]
    change = {"action": "change", "fact_id": fact["fact_id"], "expect": fact["revs"]}
    home = tmp_path / "dsh"
    install.install_dsh(data, home)

    def check(phase):
        environ = {**os.environ, "DATA_DIR": str(data), "ASK": ASK, "CHANGE": json.dumps(change), **PLACES}
        ran = subprocess.run([NODE, str(CHECK), str(home / install.PLUGIN / "index.js"), phase],
                             capture_output=True, timeout=60, env=environ)
        assert ran.returncode == 0, ran.stderr.decode("utf-8", "replace")
        return json.loads(ran.stdout)

    turn = check("turn")
    assert turn["name"] == "agents-memory-ledger" and len(turn["recalled"]) == 1, turn
    assert f"#{fact['fact_id']} " in turn["recalled"][0]["text"]
    assert turn["recalled"][0]["source"] == "agents-memory-ledger" and turn["recalled"][0]["role"] == "user"
    assert turn["subagent"] == 1 and turn["empty"] == 0 and turn["host"] == 3
    ran = {"decision": {"kind": "allow"}, "by": "plugin", "error": False}
    for key in ("allowed", "read", "never", "recall"):
        assert {name: turn[key].get(name) for name in ran} == ran, (key, turn[key])
    assert turn["rejected"] == {"decision": {"kind": "deny", "reason": NOT_APPROVED}}
    assert turn["other"]["by"] == "dsh"
    assert [one["callId"] for one in turn["asked"]] == ["call-1", "call-2"]
    assert "hallway" in turn["asked"][0]["shown"] and turn["asked"][0]["toolName"].endswith("__fact_store")
    assert turn["allowed"]["told"] == turn["never"]["told"] == [] and len(turn["otherTold"]) == 1
    assert "in the hallway" in turn["otherTold"][0] and "hallway" in turn["read"]["text"]
    assert set(json.loads(turn["recall"]["text"])) == {"context", "count"}
    get = {"tool": "fact_store", "args": {"action": "get", "fact_ids": [fact["fact_id"]]}}
    assert client.call(service, "POST", "/v1/tools/call", get, agent="codex")[1]["result"]["facts"][0]["content"] \
        == PLACES["ATTIC"]

    hermes = {"agent": "hermes", "instance": "hermes-1"}
    moved = {**change, "expect": json.loads(turn["never"]["text"])["revs"], "content": CELLAR}
    preview = client.call(service, "POST", "/v1/approvals/preview", {
        "tool": "fact_store", "args": moved, "session_id": "chat-a"}, **hermes)[1]
    assert client.call(service, "POST", "/v1/approvals/execute",
                       {"approval_token": preview["approval_token"]}, **hermes)[0] == 200
    after = check("after")["after"]
    assert after["by"] == "dsh" and len(after["told"]) == 1 and "in the cellar" in after["told"][0], after
    assert check("after")["after"]["told"] == []
