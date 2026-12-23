"""The pairs a wide recall read on 2026-12-20 (sidecar-20261220/work/int8), as requests for bench.py: the question, the facts as the
judge reads them, and the logits of that day.
    python build.py <main checkout> <questions a library> <out.json>"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "benchmarks"))
import locomo_local

main, each, out = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
asked = []
for i, sample in enumerate(json.loads((main / "training/runs/expand-20261223/work/locomo10.json").read_bytes())):
    fixture = locomo_local.prepare(sample)
    facts = {f["id"]: f["content"] for f in fixture["facts"]}
    read = json.loads((main / f"training/runs/sidecar-20261220/work/int8/locomo-{i}.json").read_text(encoding="utf-8"))
    queries = fixture["queries"]
    for q in queries[::max(1, len(queries) // each)][:each] if each else queries:
        rows = [(k.split("|", 1)[1], v) for k, v in read[f"{i}/{q['id']}"]["read"]]
        asked.append(dict(key=f"{i}/{q['id']}", q=q["text"], gold=q["gold"], ids=[k for k, _ in rows], docs=[facts[k] for k, _ in rows], was=[v for _, v in rows]))
out.write_text(json.dumps(asked, ensure_ascii=False), encoding="utf-8")
print(len(asked), "questions", sum(len(a["docs"]) for a in asked), "pairs")
