"""The handoff box through a real MCP client and adapter process, and the service that deletes what is overdue in it."""
import asyncio
import json
import re
import sys
import time
from pathlib import Path

import pytest
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from agents_memory_ledger import client, handoff
from agents_memory_ledger import config as settings

SRC = Path(__file__).resolve().parents[2] / "src"


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(SRC))
    data = tmp_path / "data"
    yield data
    client.stop(data)


def test_another_agent_takes_work_through_its_tool(data):
    settings.write(data, {"handoff.main": "codex"})
    past = handoff.Box(data, clock=lambda: time.time() - 4 * handoff.DAY)  # a round that was over four days ago
    old = past.post("codex", to="zcode", title="old", rules="<task>Say y.</task>", jobs=[{"text": "x"}])["round"]
    job = past.next("zcode", past.hello("zcode")["seat"])["jobs"][0]
    past.hand_in(job["job"], job["code"], "<answer>y</answer>")
    past.take("codex", old)
    number = past.post("codex", to="antigravity", title="new", rules="<task>Count up to the number.</task>", jobs=[{"text": "3"}])["round"]

    async def session():
        server = StdioServerParameters(command=sys.executable, args=[
            "-m", "agents_memory_ledger.adapters.mcp", "--agent", "antigravity", "--data-dir", str(data)])
        async with stdio_client(server) as (read, write), ClientSession(read, write) as mcp:
            await mcp.initialize()

            async def call(**args):
                result = await mcp.call_tool("handoff", args, read_timeout_seconds=30.0)
                return json.loads(result.content[0].text), result.is_error

            tools = {tool.name: tool for tool in (await mcp.list_tools()).tools}
            assert "Only when the user tells you" in tools["handoff"].description
            refused, failed = await call(action="post", to="zcode", title="x", jobs=[{"text": "x"}])
            assert failed and "Only the user's main agent" in refused["error"]
            seat = (await call(action="hello", model="made-up-1"))[0]["seat"]
            said = (await call(action="next", seat=seat))[0]["say"]
            code = re.search(r"--code (\w+)", said)[1]
            assert (await call(action="hand_in", job=f"{number}/001", code=code, result="<answer>1 2 3</answer>"))[0]["accepted"]

    asyncio.run(session())
    box = handoff.Box(data)
    ends = time.monotonic() + 20
    gone = box.folder / f"{handoff.ROUND}{old}"
    while gone.exists() and time.monotonic() < ends:  # the service, which nobody asked
        time.sleep(0.2)
    assert not gone.exists() and (box.folder / f"{handoff.ROUND}{number}").is_dir()
    assert box.take("codex", number)["answers"][0]["text"] == "<answer>1 2 3</answer>\n"
