"""Validate and summarize saved local reader receipts. No inference."""
import json
import statistics
from pathlib import Path

prefix = "locomo-dated-0-"
root = Path("results")
ledger = json.loads((root / (prefix + "ledger-qa.json")).read_bytes())
lines = ["|配置|命中|找齐|F1|记忆 tokens|P50 ms|P95 ms|对抗题返回|严格拒答|独有命中题号（相对 Ledger）|",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]


def hit(r):
    return bool(set(r["shown"]) & set(r["gold"]))


for path in sorted(root.glob(prefix + "*-qa.json")):
    mode = path.name[len(prefix):-8]
    rows = json.loads(path.read_bytes())
    assert len(rows) == len(ledger) == 199
    for i, (a, b) in enumerate(zip(rows, ledger, strict=True)):
        assert int(a["qid"]) == i and a["gold"] == b["gold"] and a["category"] == b["category"]
        assert len(set(a["shown"])) == len(a["shown"]) <= 5
    valid = [r for r in rows if r["gold"]]
    adv = [r for r in rows if r["category"] == 5]
    assert len(valid) == 149 and len(adv) == 47
    extra = [a["qid"] for a, b in zip(rows, ledger, strict=True) if hit(a) and not hit(b)]
    ms = sorted(r["ms"] for r in rows)
    f1 = statistics.mean(r["f1"] for r in rows if r["category"] != 5)
    tokens = statistics.mean(r["tokens"] for r in rows)
    full = sum(set(r["gold"]) <= set(r["shown"]) for r in valid)
    latency = f"{ms[99]:.1f}|{ms[189]:.1f}" if ms[-1] else "—|—"
    lines.append(f"|{mode}|{sum(map(hit, valid))}|{full}|{100*f1:.2f}|{tokens:.1f}|{latency}|"
                 f"{sum(bool(r['shown']) for r in adv)}|{sum(r['abstain'] for r in adv)}|{', '.join(extra)}|")
(root / "peer-metrics.md").write_text("\n".join(lines)+"\n", encoding="utf8")
