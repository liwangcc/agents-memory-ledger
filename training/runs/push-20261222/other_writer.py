"""WSL, INT8. The best four of screen.py and the shipped adapter on R-A1 and R-A2 (used, written by Claude): each question with
the facts it should get and the traps set for it. Writes readings and ids to work/, never a text.  other_writer.py <keeper dir>"""
import json, os, sys, tempfile, time
from pathlib import Path
H = Path(__file__).resolve().parent; ROOT = H.parents[2]; OUT = H / "work/other.json"; NAMES = ("shipped", "20261220-2/3", "20261218-1/2", "20261218-1/3", "20261220-1/2")
def pairs(keeper):
    for n in (1, 2):
        w = json.loads((Path(keeper) / f"recall-acceptance-{n}/R-A{n}.json").read_text(encoding="utf-8")); w = w["workspaces"] if isinstance(w, dict) else w
        for at, x in enumerate(w):
            facts = {f["id"]: f for f in x["facts"]}
            for q in x["queries"]:
                yes, unsure = set(q.get("yes") or []), set(q.get("unsure") or [])
                for side, ids in (("yes", yes), ("no", set(q.get("decoys") or []) - yes - unsure)):
                    for i in sorted(ids): yield dict(id=f"R-A{n}/{at}/{q['id']}", fact=i, side=side, form="alone", cat=q["cat"]), q["text"], facts[i]["content"]
if __name__ == "__main__":
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "training/runs/sidecar-20261220")]
    from safetensors.torch import load_file
    import bench
    tick = time.time(); rows = list(pairs(sys.argv[1])); os.environ.update(SEMANTIC_DB=str(Path(tempfile.mkdtemp()) / "none.db"), SEMANTIC_STORE_ID="x", SEMANTIC_CACHE=tempfile.mkdtemp(), SEMANTIC_LOG="", SEMANTIC_DEVICE="cuda",
        SEMANTIC_JUDGE_PROFILE="instinct-2b-int8", SEMANTIC_JUDGE_MODEL=str(bench.I2B), SEMANTIC_JUDGE_ADAPTER=str(bench.ADAPTER), SEMANTIC_WIDE_HS="")
    import managed_server as server
    server.STATE.update(device="cuda"); server.load_judge(); model = server.STATE["judge"][1]; server.STATE["window"] = 16; out = {}
    texts = [server.pair_prefix(server._JUDGE_HEAD, server._JUDGE_READINGS["strict"], q) + server.judge_doc(d, "") + server._JUDGE_TAIL for _, q, d in rows]; order = sorted(range(len(rows)), key=lambda i: len(texts[i]))
    print("loaded", round(time.time() - tick), "s;", len(rows), "pairs", flush=True)
    for name in NAMES:
        t = time.time(); path = bench.ADAPTER if name == "shipped" else ROOT / f"training/runs/judge-instinct-2b-{name.split('/')[0]}/epoch-{name[-1]}/instinct.safetensors"; w = load_file(str(path))
        for i, projection in enumerate(model.recall_projections):
            key = f"model.layers.{i // 3}.mlp.{('gate_proj', 'up_proj', 'down_proj')[i % 3]}"; projection.a.copy_(w[f"{key}.lora_A.weight"].to(projection.a)); projection.b.copy_(w[f"{key}.lora_B.weight"].to(projection.b))
        got = [None] * len(rows)
        for at in range(0, len(order), 16):
            for i, v in zip(order[at:at + 16], server._judge_whole([texts[i] for i in order[at:at + 16]])): got[i] = v
        out[name] = got; OUT.write_text(json.dumps(dict(rows=[r for r, *_ in rows], scores=out)), encoding="utf-8"); print(name, round(time.time() - t), "s", flush=True)
    print("finished", flush=True); os._exit(0)
