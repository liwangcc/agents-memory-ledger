"""Reader table for the second cross-evaluation (2026-12-16), no remote calls.

Usage: python benchmarks/cross16_report.py <locomo10.json> <longmemeval_s_cleaned.json> <evaluate_qa.py>
"""

import json
import sys
from pathlib import Path
from statistics import mean

import full_report as fr  # imported before use_cross16; only its receipt check qa_data is reused
import shared_reader as s
from lme_cases import cases

FIRST = Path("results/full-local")
NAMES = {
    "ledger": "Ledger 0.6B",
    "ledger-2b-bf16": "Ledger 2B BF16",
    "ledger-2b-int8": "Ledger 2B INT8",
    "hindsight-local": "Hindsight-local",
    "mem0-plus": "Mem0-plus",
    "mem0": "Mem0",
    "claudemem": "Claude-Mem",
}


def summary(folder, modes, model):
    def rows(name):
        payload = json.loads((folder / f"{name}.json").read_bytes())
        assert payload["model"] == model, name
        return payload["rows"]

    out = {}
    for m in modes:
        loc = [r for i in range(10) for r in rows(f"locomo-{i}-{m}")]
        qa = rows(f"lme-qa-{m}")
        grade = {r["qid"]: r["correct"] for r in rows(f"lme-grade-{m}")}
        pos, neg = [r for r in loc if "f1" in r], [r for r in loc if "f1" not in r]
        upd, abst = [r for r in qa if "f1" in r], [r for r in qa if "f1" not in r]
        assert (len(loc), len(pos), len(upd), len(abst), len(grade)) == (1986, 1540, 72, 30, 102), m
        out[m] = {
            "f1": round(mean(r["f1"] for r in pos) * 100, 2),
            "refuse": sum(r["abstain"] for r in neg),
            "wrong_refuse": sum(r["abstain"] for r in pos),
            "lme_qa_pass": sum(grade[r["qid"]] for r in upd),
            "lme_abs_pass": sum(grade[r["qid"]] for r in abst),
            "lme_f1": round(mean(r["f1"] for r in upd) * 100, 2),
            "lme_refuse": sum(r["abstain"] for r in abst),
            "lme_wrong_refuse": sum(r["abstain"] for r in upd),
        }
    return out


def main():
    d, l, j = sys.argv[1:4]
    first_modes, first_model = s.MODES, s.MODEL
    old = summary(FIRST, first_modes, first_model)
    archived = json.loads((FIRST / "metrics.json").read_bytes())
    for m in first_modes:  # self-check: the same code reproduces the first round's published numbers
        a, b = archived["all"][m], archived["lme"][m]
        assert old[m] == {
            "f1": a["f1"],
            "refuse": a["refuse"],
            "wrong_refuse": a["wrong_refuse"],
            "lme_qa_pass": b["qa_pass"],
            "lme_abs_pass": b["abs_pass"],
            "lme_f1": b["f1"],
            "lme_refuse": b["refuse"],
            "lme_wrong_refuse": b["wrong_refuse"],
        }, m

    s.use_cross16()
    fr.OUT, fr.MODEL = s.OUT, s.MODEL  # qa_data checks against its own module globals
    data, items = s.source(d), cases(l)
    assert len(fr.qa_data(s.locomo_jobs(data))) == 1986 * len(s.MODES)
    assert len(fr.qa_data(s.lme_jobs(items))) == len(fr.qa_data(s.judge_jobs(items, j), judge=True)) == 102 * len(s.MODES)
    new = summary(s.OUT, s.MODES, s.MODEL)

    (s.OUT / "metrics.json").write_text(
        json.dumps({"model": s.MODEL, "rows": new, "first_reader": {"model": first_model, "rows": old}}, indent=2) + "\n",
        encoding="utf8",
    )
    print("|路径|LoCoMo F1|对抗拒答 /446|可答误拒 /1,540|LME 更新判对 /72|LME 拒答判对 /30|LME 严格拒答 /30|LME 更新误拒 /72|")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for m, r in new.items():
        cells = ("f1", "refuse", "wrong_refuse", "lme_qa_pass", "lme_abs_pass", "lme_refuse", "lme_wrong_refuse")
        print(f"|{NAMES[m]}|" + "|".join(str(r[k]) for k in cells) + "|")
    print("\n|路径（新读者 − 旧读者）|LoCoMo F1|对抗拒答|可答误拒|LME 更新判对|LME 拒答判对|")
    print("|---|---:|---:|---:|---:|---:|")
    for m in first_modes:
        cells = ("f1", "refuse", "wrong_refuse", "lme_qa_pass", "lme_abs_pass")
        print(f"|{NAMES[m]}|" + "|".join(f"{new[m][k] - old[m][k]:+.2f}".rstrip("0").rstrip(".") for k in cells) + "|")


if __name__ == "__main__":
    main()
