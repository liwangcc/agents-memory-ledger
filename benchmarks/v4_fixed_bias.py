"""One aggregate J-H and J-T evaluation at the six-decimal bias chosen on J-dev."""

import argparse
import json
from pathlib import Path

import diagnose_jdev as dev
import judge


BIAS = -2.976636
GATES = {"hit5_min": 148, "wrong_full_answerable_max": 97, "noise_rows_max": 81, "without_T12_targets_min": 9}
RESULTS = dev.RUN / "results"
OUTPUT = RESULTS / "J-H-J-T-fixed-bias-20261209.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--race", type=Path, default=judge.ROOT.parent / "hermes-optimization/memory/recall-race")
    args = parser.parse_args()
    if OUTPUT.exists():
        parser.error(f"Result already archived in {OUTPUT}")

    judge.check_base(args.base)
    manifest = judge.load(dev.RUN / "manifest.json")
    adapter_sha = judge.file_sha(dev.RUN / "adapter_model.safetensors")
    assert adapter_sha == manifest["adapter_sha256"] == "e4a447093be12a63cf9a633f37741e7ef73ee4f572881e16a940064433fee4b6"
    assert judge.file_sha(dev.RUN / "adapter_config.json") == "e8d60c8890883457610fc632cb1d1678e5267a0204f48bb3d5700989c21280b0"
    rule_sha = judge.file_sha(Path(judge.rule.__file__))
    old_h, old_t = (judge.load(RESULTS / f"{code}-20261209-101453.json") for code in ("J-H", "J-T"))
    assert old_h["rule_sha256"] == old_t["rule_sha256"] == rule_sha
    assert old_h["run"] == old_t["run"] == dev.RUN.name
    assert judge.rule._BIAS == -2.1772

    rows, _ = judge.cases(args.race)
    h = [r for r in rows if r["group"] == "test"]
    t = [r for r in rows if r["group"] == "tasks"]
    t_without = [r for r in t if r["key"] != "task:T12"]
    held_out = h + t
    assert (len(h), len(t), len(t_without), len({r["key"] for r in held_out})) == (360, 36, 35, 396)
    assert (sum(bool(r["targets"]) for r in h), sum(len(r["targets"]) for r in t),
            sum(len(r["targets"]) for r in t_without)) == (165, 25, 24)

    dev.score(held_out, args.base, dev.RUN, "student")
    full = {r["key"]: dev.display(r, "student", BIAS)["full"] for r in held_out}
    fixed = {name: judge.metrics(group, full) for name, group in (
        ("J-H", h), ("J-T", t), ("J-T_without_T12", t_without))}
    mh, mt = fixed["J-H"], fixed["J-T_without_T12"]
    passed = dict(hit5=mh["hit5"] >= GATES["hit5_min"],
                  wrong_full_answerable=mh["wrong_full_answerable"] <= GATES["wrong_full_answerable_max"],
                  noise_rows=mh["noise_rows"] <= GATES["noise_rows_max"],
                  without_T12=mt["targets_in_full"] >= GATES["without_T12_targets_min"])

    report = dict(run=dev.RUN.name, adapter_sha256=adapter_sha, base_sha256=judge.BASE_SHA,
                  rule_sha256=rule_sha, versions=judge.train.versions(), device=judge.torch.cuda.get_device_name(),
                  original_bias=judge.rule._BIAS, fixed_bias=BIAS, gates=GATES, passed=passed,
                  all_passed=all(passed.values()), fixed=fixed,
                  scored_pairs={k: sum(len(r["docs"]) for r in group) for k, group in (("J-H", h), ("J-T", t))})
    for arm, archive_key in (("original", "student"), ("recall_lora_original", "0.6B-recall-lora")):
        report[arm] = {"J-H": old_h[archive_key]["metrics"], "J-T": old_t[archive_key]["metrics"],
                       "J-T_without_T12": old_t[archive_key]["without_T12"]}
    with OUTPUT.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({"fixed": fixed, "passed": passed}))


if __name__ == "__main__":
    main()
