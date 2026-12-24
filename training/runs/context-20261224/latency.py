"""latency.py's run with an agent's reply to somebody else in front of every message: python latency.py <bank.jsonl for the replies> <latency.py's arguments ...>"""
import json, random, sys
from pathlib import Path
from runpy import run_path
run = run_path(str(Path(__file__).resolve().parents[1] / "speed-20261223" / "latency.py"))["run"]
import ledger_service as pmb
said = [m["before"][-1]["text"] for r in map(json.loads, Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()) for m in r["messages"] if m["before"]]; rng, call = random.Random(20261224), pmb.client.call
def asked(service, method, path, body=None, **k): return call(service, method, path, {**body, "before": rng.choice(said)} if path == "/v1/recall" else body, **k)
pmb.client.call = asked; run(*sys.argv[2:])
