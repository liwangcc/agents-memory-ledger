"""How long a host waits for the process it starts before each message (Codex, ZCode, Claude Code) and after each tool (ZCode, Claude Code), beside
what the service itself takes: two source trees in turn, against one service of their own on an empty directory, with no model.
    python hook.py <src dir before> <src dir after> [runs]"""
import json, os, statistics, subprocess, sys, tempfile, time
from pathlib import Path

before, after, *more = sys.argv[1:]; runs = int(more[0]) if more else 15
EVENTS = {"before a message, codex": ("codex", lambda n: dict(hook_event_name="UserPromptSubmit", session_id=f"s{n}", prompt="Which shelf holds the red umbrella this winter?")),
          "before a message, zcode": ("zcode", lambda n: dict(hook_event_name="UserPromptSubmit", session_id=f"z{n}", prompt="Which shelf holds the red umbrella this winter?")),
          "after a tool, zcode": ("zcode", lambda n: dict(hook_event_name="PostToolUse", session_id="s0", tool_name="Read", tool_input={"path": "a.txt"})),
          "before a Ledger tool, zcode": ("zcode", lambda n: dict(hook_event_name="PreToolUse", session_id="s0", tool_name="mcp__agents_memory_ledger__fact_store", tool_input={"action": "search", "query": "umbrella"}, permission_mode="default"))}


def once(src, agent, event, data):
    env = {**os.environ, "PYTHONPATH": src}; start = time.perf_counter()
    out = subprocess.run([sys.executable, "-m", "agents_memory_ledger.adapters.codex_hook", "--agent", agent, "--data-dir", str(data)], input=json.dumps(event).encode(), capture_output=True, env=env)
    assert out.returncode == 0 and not out.stderr, out.stderr[-600:]; return (time.perf_counter() - start) * 1000, out.stdout


sys.path.insert(0, before); os.environ["PYTHONPATH"] = before
from agents_memory_ledger import client
tell = lambda v: f"median {statistics.median(v):4.0f} ms, {min(v):4.0f} to {max(v):4.0f}"
with tempfile.TemporaryDirectory(prefix="hook-") as tmp:
    data = Path(tmp, "data"); service = client.ensure(data)
    try:
        status, added = client.call(service, "POST", "/v1/tools/call", {"tool": "fact_store", "args": {"action": "add", "title": "The red umbrella", "content": "The red umbrella is on the second shelf this winter.", "origin": "said"}, "session_id": "setup"}, agent="bench"); print("a fact to find:", status, str(added)[:120])
        bare = [];
        for _ in range(runs): start = time.perf_counter(); subprocess.run([sys.executable, "-c", "pass"], capture_output=True); bare.append((time.perf_counter() - start) * 1000)
        print("python that does nothing:", tell(bare)); served = []
        for n in range(runs): start = time.perf_counter(); client.call(service, "POST", "/v1/recall", {"prompt": "Which shelf holds the red umbrella this winter?", "session_id": f"direct{n}", "source": "unverified"}, agent="bench"); served.append((time.perf_counter() - start) * 1000)
        print("the service alone, a recall by words:", tell(served))
        for name, (agent, event) in EVENTS.items():
            took, said = {before: [], after: []}, {before: [], after: []}
            for n in range(runs):
                for src in ((before, after) if n % 2 else (after, before)):
                    e = event(n); e["session_id"] += "a" if src == after else "b"; ms, out = once(src, agent, e, data); took[src].append(ms); said[src].append(out)
            same = [a.replace(b"x", b"") == b.replace(b"x", b"") for a, b in zip(said[before], said[after])]
            print(f"{name}: before {tell(took[before])} | after {tell(took[after])} | the same answer {sum(same)} of {runs}, {len(said[after][0])} bytes", flush=True)
    finally: client.stop(data)
