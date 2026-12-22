"""WSL, INT8. Step 0 of PLAN.md: the 18 stored 2B adapters and the shipped one on gpt-3 and gpt-4, which none was trained on.
Stage 1: the question as it stands with its fact. Stage 2, the best four and the shipped one: the question in a long message
read whole, and the piece the product cuts out of one. work/screen.json holds every reading; screen_report.py counts."""
import json, os, random, re, sys, tempfile, time
from pathlib import Path
H = Path(__file__).resolve().parent; ROOT = H.parents[2]; N = ROOT / "training/runs/prompt-noise-20261221"
sys.path[:0] = [str(ROOT / "src"), str(N), str(N / "work/comma"), str(ROOT / "training/runs/sidecar-20261220")]
import run, comma
from agents_memory_ledger import user_input
from agents_memory_ledger.engine.semantic import pieces
OUT = H / "work/screen.json"; SHIPPED = "shipped"
def groups():
    left = {str(x) for x in json.loads((ROOT / "training/recall/new-20261218/decisions-long.json").read_text(encoding="utf-8"))["left_out"]}
    for s in ("gpt-3", "gpt-4"):
        for r in map(json.loads, filter(str.strip, (ROOT / f"training/recall/new-20261218/{s}.jsonl").read_text(encoding="utf-8-sig").splitlines())):
            yield r, {side: r[side].strip() for side in ("yes", "no") if r.get(side) and not any(r["id"] in x and side in x for x in left)}
def forms():
    frames = [json.loads((N / f"frames-{w}.json").read_text(encoding="utf-8")) for w in ("dev", "test")]; alone, dressed = [], []
    for r, sides in groups():
        lang = "zh" if re.search("[\u4e00-\u9fff]", r["yes"]) else "en"; rng = random.Random(r["id"])
        shells = [(f, k, s) for w in frames for k in ("request", "long", "over500") for f in w[lang][k] for s in ("as is", "commas")]; rng.shuffle(shells)
        for side, q in sides.items():
            alone.append(dict(id=r["id"], side=side, form="alone", q=q, doc=r["fact"], kind=r["kind"]))
            held = 0
            for n, (f, k, s) in enumerate(shells):  # the same shells for both questions of a group
                dress = comma.commas if s == "commas" else str; m = dress(run.fill(f, q)); core = dress(q).rstrip("。.？?！!；;,， ")
                if n == 0: dressed.append(dict(id=r["id"], side=side, form="whole", q=user_input.ends(m, 500), doc=r["fact"], kind=r["kind"]))
                parts = pieces.split(m); hold = [p for p in parts if core in p]
                if hold and len(parts) > 1 and held < 2: dressed.append(dict(id=r["id"], side=side, form="piece", q=hold[0], doc=r["fact"], kind=r["kind"])); held += 1
                if held == 2: break
    return alone, dressed
if __name__ == "__main__":
    import torch
    from safetensors.torch import load_file
    import bench
    tick = time.time(); os.environ.update(SEMANTIC_DB=str(Path(tempfile.mkdtemp()) / "none.db"), SEMANTIC_STORE_ID="x", SEMANTIC_CACHE=tempfile.mkdtemp(), SEMANTIC_LOG="", SEMANTIC_DEVICE="cuda",
        SEMANTIC_JUDGE_PROFILE="instinct-2b-int8", SEMANTIC_JUDGE_MODEL=str(bench.I2B), SEMANTIC_JUDGE_ADAPTER=str(bench.ADAPTER), SEMANTIC_WIDE_HS="")
    import managed_server as server
    server.STATE.update(device="cuda"); server.load_judge(); tok, model, *_ = server.STATE["judge"]; server.STATE["window"] = 16
    files = {SHIPPED: bench.ADAPTER, **{f"{p.parts[-3][-10:]}/{p.parts[-2][-1]}": p for p in sorted((ROOT / "training/runs").glob("judge-instinct-2b-*/epoch-*/instinct.safetensors"))}}
    assert len(files) == 19
    def wear(path):
        w = load_file(str(path)); names = [f"model.layers.{i}.mlp.{p}" for i in range(24) for p in ("gate_proj", "up_proj", "down_proj")]
        for name, projection in zip(names, model.recall_projections, strict=True):
            for buffer, letter in ((projection.a, "A"), (projection.b, "B")): buffer.copy_(w[f"{name}.lora_{letter}.weight"].to(buffer))
    prefix = lambda q: server.pair_prefix(server._JUDGE_HEAD, server._JUDGE_READINGS["strict"], q)
    def read(rows):
        texts = [prefix(r["q"]) + server.judge_doc(r["doc"], "") + server._JUDGE_TAIL for r in rows]; order = sorted(range(len(rows)), key=lambda i: len(texts[i])); out = [None] * len(rows)
        for at in range(0, len(order), 16):
            part = order[at:at + 16]
            for i, v in zip(part, server._judge_whole([texts[i] for i in part])): out[i] = v
        return out
    alone, dressed = forms(); done = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {"alone": {}, "dressed": {}}
    print("loaded", round(time.time() - tick), "s;", len(alone), "alone,", len(dressed), "dressed", flush=True)
    for name, path in files.items():
        if name in done["alone"]: continue
        t = time.time(); wear(path); done["alone"][name] = read(alone); OUT.write_text(json.dumps(done), encoding="utf-8"); print(name, round(time.time() - t), "s", flush=True)
    import screen_report
    for name in [SHIPPED, *screen_report.best(done["alone"], alone, 4)]:
        if name in done["dressed"]: continue
        t = time.time(); wear(files[name]); done["dressed"][name] = read(dressed); OUT.write_text(json.dumps(done), encoding="utf-8"); print("dressed", name, round(time.time() - t), "s", flush=True)
    print("finished", round(time.time() - tick), "s; peak MiB", torch.cuda.max_memory_allocated() >> 20, flush=True); os._exit(0)
