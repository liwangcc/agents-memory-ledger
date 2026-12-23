"""WSL, INT8, the product's own judge. Reads every pair record.py kept, and the pairs of work/dev.jsonl, with one adapter after another.
    read.py <set,set> <name=path or shipped>...    -> work/scores-<set>-<name>.json; a set is dev, old, pairs or history"""
import json, os, sys, tempfile, time
from pathlib import Path
H = Path(__file__).resolve().parent; ROOT = H.parents[2]; sys.path[:0] = [str(ROOT / "src"), str(ROOT / "training/runs/sidecar-20261220")]
def history():
    """J-H and J-T, 396 questions with their ten candidates (read only, the user allowed it on 2026-12-22)."""
    from types import SimpleNamespace  # training/keeping/lora.py is sealed and still imports a module that went with the 0.6B
    sys.modules.setdefault("agents_memory_ledger.deciding", SimpleNamespace(QUESTION=""))
    sys.path.insert(0, str(ROOT / "training")); import evaluate_20261218 as old; return old.historical()[0]
def pairs(which):
    """The distinct (question, fact) pairs of a set, in a fixed order."""
    if which == "pairs": return list(dict.fromkeys((r["q"], r["doc"]) for r in map(json.loads, (H / "work/dev.jsonl").read_text(encoding="utf-8").splitlines())))
    if which == "history": return list(dict.fromkeys((r["q"], d["doc"]) for r in history() for d in r["docs"]))
    d = json.loads((H / f"work/reads-{which}.json").read_text(encoding="utf-8")); out = {}
    for r in d["rows"]:
        for x in r.get("whole", {}).get("facts", ()): out[r["q"], d["facts"][f"{r['store']}|{x['f']}"]] = None
        for x in r.get("pieces", ()): out[x["q"], d["facts"][f"{r['store']}|{x['f']}"]] = None
    return list(out)
def main(sets, *names):
    from safetensors.torch import load_file
    import bench
    tick = time.time(); os.environ.update(SEMANTIC_DB=str(Path(tempfile.mkdtemp()) / "none.db"), SEMANTIC_STORE_ID="x", SEMANTIC_CACHE=tempfile.mkdtemp(), SEMANTIC_LOG="", SEMANTIC_DEVICE="cuda",
        SEMANTIC_JUDGE_PROFILE="instinct-2b-int8", SEMANTIC_JUDGE_MODEL=str(bench.I2B), SEMANTIC_JUDGE_ADAPTER=str(bench.ADAPTER), SEMANTIC_WIDE_HS="")
    import managed_server as server
    server.STATE.update(device="cuda"); server.load_judge(); model = server.STATE["judge"][1]; server.STATE["window"] = 6; import torch; torch.cuda.set_per_process_memory_fraction(.62)  # 16 at once filled the card and pushed the computer out of memory
    for name in names:
        name, _, path = name.partition("="); todo_sets = [x for x in sets.split(",") if not (H / f"work/scores-{x}-{name}.json").exists()]  # goes on where it was stopped
        if not todo_sets: continue
        w = load_file(str(path or bench.ADAPTER))
        for i, projection in enumerate(model.recall_projections):
            key = f"model.layers.{i // 3}.mlp.{('gate_proj', 'up_proj', 'down_proj')[i % 3]}"; projection.a.copy_(w[f"{key}.lora_A.weight"].to(projection.a)); projection.b.copy_(w[f"{key}.lora_B.weight"].to(projection.b))
        for which in todo_sets:
            t = time.time(); todo = pairs(which); texts = [server.pair_prefix(server._JUDGE_HEAD, server._JUDGE_READINGS["strict"], q) + d + server._JUDGE_TAIL for q, d in todo]; order = sorted(range(len(todo)), key=lambda i: len(texts[i])); got = [None] * len(todo)
            for at in range(0, len(order), 24):
                for i, v in zip(order[at:at + 24], server._judge_whole([texts[i] for i in order[at:at + 24]])): got[i] = round(v, 5)
            (H / f"work/scores-{which}-{name}.json").write_text(json.dumps(got), encoding="utf-8"); print(which, name, len(todo), "pairs", round(time.time() - t), "s | since start", round(time.time() - tick), flush=True)
    os._exit(0)
if __name__ == "__main__": main(*sys.argv[1:])
