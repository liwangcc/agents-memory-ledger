"""The four registered stage-2 lines for the frozen hs checkpoint, on this machine, through the product path.

training/runs/sidecar-20261220/bench.py and measure.py run as committed. Three things are swapped in this process
only, none in the product: the hs directory (the frozen checkpoint, or the original with `original`), the hashes
wide_judge insists on, and for line 2 the gap of the standalone rule. Reads the public fixture file for gold
(rerank-cross common.FIXTURES) and nothing else outside the repository but the models. Inside WSL, see lines_local.sh.

    lines_local.py e2e <tag> <hs|bf16-hs> <gap or -> <locomo|lme>...   end to end into work/lines/<tag>/
    lines_local.py gap <tag>              the smallest gap keeping 99% of the hits of showing five, read off the
                                          first five LoCoMo conversations of a run made with a gap of 99
    lines_local.py sum <tag> <group> <suite>   hits, full, extra bodies, latency -> results/.../lines/<tag>/
    lines_local.py jdev <tag>             line 3: J-dev by language (rank only)
    lines_local.py speed                  line 4: the original and the frozen weights, CUDA and CPU 4 threads
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "sidecar-20261220"))
import bench  # noqa: E402  puts pipeline-20261219, src and the semantic runtime on the path

FROZEN = json.loads((ROOT / "results/hs-candidates-20261220/frozen-stage2.json").read_text(encoding="utf-8"))["frozen"]
CKPT = HERE / "work/stage2" / FROZEN["arm"] / f"epoch-{FROZEN['epoch']}"
ORIGINAL = HERE / "work/hs-rerank-1"
OUT = ROOT / "results/hs-candidates-20261220/lines"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def point(tag, hs=CKPT):
    """bench (and measure, imported after this) at *hs* and at this tag's folders."""
    import wide_judge
    if hs == CKPT:
        assert sha(hs / "model.safetensors") == FROZEN["weights_sha256"], "not the frozen weights"
    wide_judge._FILES = {name: sha(hs / name) for name in wide_judge._FILES}
    bench.HS, bench.WORK, bench.OUT = hs, HERE / "work/lines" / tag, OUT / tag
    bench.OUT.mkdir(parents=True, exist_ok=True)


def e2e(tag, group, gap, *suites):
    point(tag, ORIGINAL if tag.startswith("original") else CKPT)
    if gap != "-":
        from agents_memory_ledger.engine.semantic import wide_recall
        wide_recall.RULES[("hs-rerank-1", None)] = (float(gap), None)
    bench.run(argparse.Namespace(group=group, parity=False, measure=False, suites=list(suites), limit=None))


def rows_of(tag, group, suite):
    out = {}
    for file in sorted((HERE / "work/lines" / tag / group).glob(suite + "-*.json")):
        out.update(json.loads(file.read_text(encoding="utf-8")))
    return out


def gap(tag):
    from lab import cut, judge, order, total
    from pipe import golds
    gold, rows = golds()["locomo"], rows_of(tag, "hs", "locomo")
    assert set(rows) == set(gold)
    scores = {q: dict(map(tuple, r["read"])) for q, r in rows.items()}
    halves = [[q for q, g in gold.items() if g["targets"] and (int(g["conv"]) < 5) == first] for first in (True, False)]
    tally = lambda ids, value: total([judge("locomo", gold[q], cut(order(scores[q], scores[q]), scores[q], "gap", value))
                                      for q in ids])
    full = tally(halves[0], 99)
    picked = next(g / 2 for g in range(1, 33) if tally(halves[0], g / 2)["hit"] >= .99 * full["hit"])
    report = dict(gap=picked, first_five=dict(fill=full, at_gap=tally(halves[0], picked)),
                  last_five=dict(fill=tally(halves[1], 99), at_gap=tally(halves[1], picked)),
                  all=dict(fill=tally(halves[0] + halves[1], 99), at_gap=tally(halves[0] + halves[1], picked)))
    (OUT / tag).mkdir(parents=True, exist_ok=True)
    (OUT / tag / "gap.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report))


def summary(tag, group, suite):
    point(tag)
    import measure
    measure.end_to_end(group, suite)


def jdev(tag):
    point(tag, ORIGINAL if tag.startswith("original") else CKPT)
    import wide_judge
    model = wide_judge.CrossEncoder(bench.HS, "cuda")
    dev = json.loads((ROOT / "benchmarks/results/scenario-v1/b1/jdev.json").read_text(encoding="utf-8"))
    bench.WORK.mkdir(parents=True, exist_ok=True)
    (bench.WORK / "hs-language.json").write_text(json.dumps({r["key"]: model(r["q"], [d["doc"] for d in r["docs"]])
                                                             for r in dev if r["docs"]}), encoding="utf-8")
    import measure
    measure.languages()


def speed():
    import torch
    import wide_judge
    requests = json.loads((HERE.parent / "pipeline-20261219/work/request-d60b20.json").read_text(encoding="utf-8"))[:31]
    report = {}
    for name, folder in (("original", ORIGINAL), ("frozen", CKPT)):
        wide_judge._FILES = {n: sha(folder / n) for n in wide_judge._FILES}
        for device in ("cuda", "cpu"):
            torch.set_num_threads(4)
            model, times = wide_judge.CrossEncoder(folder, device), []
            for r in requests:
                docs = [v for _, v in r["docs"]][:46]
                start = time.perf_counter()
                assert len(model(r["text"], docs)) == 46
                if device == "cuda":
                    torch.cuda.synchronize()
                times.append(bench.ms(start))
            report[f"{name} {device}"] = bench.percentiles(times[1:])
            del model
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "speed.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    {"e2e": e2e, "gap": gap, "sum": summary, "jdev": jdev, "speed": speed}[sys.argv[1]](*sys.argv[2:])
