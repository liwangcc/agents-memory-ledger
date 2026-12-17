"""PrecisionMemBench reports side by side: Ledger's runs and the baselines the benchmark commits.

    python benchmarks/precisionmembench/summarize.py <benchmark checkout> [<ledger report> ...]

Reads test-results/baseline/{,session-}retrieval-report-*.json and the given Ledger reports; prints one row per
provider with the leaderboard's own fields, and the per-category passes of the Ledger reports."""
import json
import sys
from collections import Counter
from pathlib import Path


def row(name: str, report: dict) -> str:
    r = report["retrieval"]
    return (f"| {name} | {r['totalPassed']}/{r['totalCases']} | {r['activeRetrievalPasses']} | "
            f"{r['passTypes']['structural']} | {r['passTypes']['triviallyEmpty']} | {r['meanPrecision']:.3f} | "
            f"{r['meanRecall']:.3f} | {r['p50LatencyMs']:.0f} |")


def main(checkout: str, *ledger: str) -> None:
    base = Path(checkout) / "test-results" / "baseline"
    print("| provider | passed | active | structural | empty | mean precision | mean recall | p50 ms |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for path in ledger:
        print(row(Path(path).stem.replace("retrieval-report-", ""), json.loads(Path(path).read_text("utf-8"))))
    for path in sorted(base.glob("retrieval-report-*.json")):
        print(row(path.stem.replace("retrieval-report-", ""), json.loads(path.read_text("utf-8"))))
    for path in ledger:
        cases = json.loads(Path(path).read_text("utf-8"))["cases"]
        total, passed = Counter(c["category"] for c in cases), Counter(c["category"] for c in cases if c["passed"])
        print(f"\n{Path(path).name}: " + ", ".join(f"{k} {passed[k]}/{n}" for k, n in total.most_common()))
        returned = [len(c["relevantBeliefs"]) for c in cases]
        print(f"  beliefs returned per case: mean {sum(returned) / len(returned):.2f}, none in "
              f"{sum(n == 0 for n in returned)}/{len(returned)}")


if __name__ == "__main__":
    main(*sys.argv[1:])
