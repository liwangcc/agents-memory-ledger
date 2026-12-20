"""Seal or check the new recall source on top of the reviewed B2 inputs. Tokenization only."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import new_recall as new
import scenario_data as sd
import scenario_fit as b2
from profile_replay import matches
from scenario_keywords import ROOT, load, put, require, save
from task_recall import lines, sha
from v4_data import file_sha, row_hashes

BASE = ROOT.parent / "hermes-optimization/vendor/models/qwen3-reranker-0.6b"
REGISTER = new.HERE / "sha256.json"


def projection(report):
    rows, flips, inputs = new.drafts()
    lock = new.prior()
    hop = Path(new.judged_recall.__file__)
    require(
        report["inputs"] == inputs
        and matches(hop, lock["local_files"][hop.relative_to(ROOT).as_posix()])
        and report["compared"] == sum(1 for r in rows for _ in new.parts(r))
        and report["bge"]["vectors_sha256"]
        and report["jaccard"] == 0.5
        and report["letters3"] == 0.5
        and report["chars5"] == 0.6
        and report["cosine"] == 0.93,
        "stale or incomplete isolation",
    )
    for name in ("scenario_isolate.py", "new_isolate.py", "new_recall.py"):
        require(report["scripts"][name] == file_sha(ROOT / "training" / name), "isolation script changed")
    blocked = {h["left"][0] for h in report["findings"]}
    blocked.update(h["right"]["group"][0] for h in report["findings"] if "group" in h["right"])
    require(sorted(blocked) == report["quarantine"], "inconsistent quarantine")
    return new.project(rows, flips, blocked)


def stats(pairs):
    result = {}
    for split in ("train", "dev"):
        subset = [r for r in pairs if r["split"] == split]
        yes = sum(r["y"] for r in subset)
        result[split] = {
            "pairs": len(subset),
            "families": len({r["family"] for r in subset}),
            "YES": yes,
            "NO": len(subset) - yes,
            "kinds": dict(Counter(r["kind"] for r in subset)),
        }
    return result


def material(base, pairs):
    import train

    answers, data, _, prior = b2.checked(base, new.prior())
    offset = len(data)
    prompts = [train.judge_prompt(r["q"], r["doc"]) for r in pairs]
    ids = answers.tokenizer(prompts, add_special_tokens=False, verbose=False)["input_ids"]
    longest = max(map(len, ids))
    require(longest <= 512, "new prompt exceeds 512 tokens")
    index = defaultdict(lambda: defaultdict(list))
    for r, toks in zip(pairs, ids, strict=True):
        if r["split"] == "train":
            index[r["family"]][r["q"]].append(len(data))
        data.append(train.Example(toks, r["y"], "judge", r["kind"], r["key"], r["split"] == "dev"))
    train_ids = [i for i, row in enumerate(data) if not row.dev]
    plan, schedule = [], []
    for old, (batches, _) in zip(prior, sd.schedules(prior, index), strict=True):
        require(
            [b for b in batches if b[0] < offset] == old
            and sorted(i for b in batches for i in b) == train_ids
            and all(0 < len(b) <= 16 for b in batches),
            "changed B2 batches or incomplete coverage",
        )
        plan.append(batches)
        schedule.append({"steps": len(batches), "sha256": sha(lines([[data[i].key for i in b] for b in batches]))})
    info = {
        "b2_lock_sha256": new.PRIOR_SHA,
        "counts": {"train": len(train_ids), "dev": len(data) - len(train_ids)},
        "encoded_rows_sha256": row_hashes(data),
        "schedule": schedule,
        "seed": 0,
        "added": {
            "counts": stats(pairs),
            "encoded_rows_sha256": row_hashes(data[offset:]),
            "tokens_sha256": sha(lines(ids)),
            "maximum": longest,
            "truncated": 0,
        },
    }
    return answers, data, info, plan


def seal(base, isolation, expected, folder=new.SEALED):
    require(not folder.exists() and not (folder.parent / "sha256.json").exists(), "source already sealed")
    require(file_sha(isolation) == expected, "wrong isolation receipt")
    report = load(isolation)
    pairs = projection(report)
    info = material(base, pairs)[2]
    folder.mkdir(parents=True, exist_ok=False)
    put(folder / "pairs.jsonl", lines(pairs))
    put(folder / "isolation.json", isolation.read_bytes())
    save(
        folder / "manifest.json",
        {
            "source": new.NAME,
            "purpose": "training",
            "original_bytes_sha256": {name: file_sha(new.HERE / name) for name in report["inputs"]},
            "inputs_lf_sha256": report["inputs"],
            "isolation_sha256": expected,
            "pairs_sha256": sha(lines(pairs)),
            "split": "sha256(family) % 10 == 0 for dev",
            "split_sha256": sha(lines([[r["key"], r["split"]] for r in pairs])),
            "two_hop_script_sha256": file_sha(Path(new.judged_recall.__file__)),
            "trainer_sha256": file_sha(Path(__file__)),
            "data": info,
        },
    )
    digest = file_sha(folder / "manifest.json")
    save(
        folder.parent / "sha256.json",
        {
            "manifest_sha256": digest,
            "pairs_sha256": file_sha(folder / "pairs.jsonl"),
            "isolation_sha256": expected,
            "encoded_rows_sha256": info["encoded_rows_sha256"],
            "added_encoded_rows_sha256": info["added"]["encoded_rows_sha256"],
        },
    )
    return digest


def sealed(folder, expected):
    path = folder / "manifest.json"
    require(file_sha(path) == expected, "unexpected seal")
    meta = load(path)
    require(
        meta["source"] == new.NAME
        and meta["purpose"] == "training"
        and matches(__file__, meta["trainer_sha256"])
        and matches(new.judged_recall.__file__, meta["two_hop_script_sha256"])
        and meta["isolation_sha256"] == file_sha(folder / "isolation.json"),
        "changed source or receipt",
    )
    report = load(folder / "isolation.json")
    pairs = list(sd.read_lines(folder / "pairs.jsonl", meta["pairs_sha256"]))
    require(
        report["inputs"] == meta["inputs_lf_sha256"]
        and pairs == projection(report)
        and sha(lines([[r["key"], r["split"]] for r in pairs])) == meta["split_sha256"]
        and stats(pairs) == meta["data"]["added"]["counts"],
        "changed labels or partition",
    )
    return pairs, meta


def checked(base):
    """Same answers, examples, metadata and batch-plan interface as scenario_fit.checked."""
    reg = load(REGISTER)
    pairs, meta = sealed(new.SEALED, reg["manifest_sha256"])
    result = material(base, pairs)
    require(
        result[2] == meta["data"]
        and reg["pairs_sha256"] == meta["pairs_sha256"]
        and reg["isolation_sha256"] == meta["isolation_sha256"]
        and reg["encoded_rows_sha256"] == result[2]["encoded_rows_sha256"]
        and reg["added_encoded_rows_sha256"] == result[2]["added"]["encoded_rows_sha256"],
        "training input drift",
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    commands = parser.add_subparsers(dest="op", required=True)
    freeze = commands.add_parser("seal")
    freeze.add_argument("isolation", type=Path)
    freeze.add_argument("isolation_sha")
    commands.add_parser("check")
    args = parser.parse_args()
    if args.op == "seal":
        print(seal(args.base, args.isolation, args.isolation_sha))
    else:
        print(json.dumps(checked(args.base)[2], indent=2))
