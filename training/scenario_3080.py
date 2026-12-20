"""Move the frozen B1 recipe to A's trainer. Preserve the 4060 fallback receipts."""
import argparse
from pathlib import Path
import zipfile

import scenario_select as selector
import scenario_train as training
from scenario_keywords import B1, WORK, ROOT, load, require, save
from v4_data import file_sha
from profile_replay import current_files, matches

LOCK = B1 / "selection-lock-3080-20261218.json"
PACKAGE = WORK / "ledger-3080-b1-20261218.zip"


def preflight():
    prior = load(training.LOCK)
    require(prior["trainer_files"] == selector.trainer_hashes()
            and current_files(prior["local_files"]) == selector.local_hashes()
            and prior["baseline_sha256"] == file_sha(WORK / "live-dev.json"), "frozen inputs changed")
    official = dict(prior, trainer_device="NVIDIA GeForce RTX 3080", trainer_versions=selector.VER,
                    fallback_reason=None, replaces_diagnostic_sha256=file_sha(training.LOCK),
                    runner_sha256=file_sha(Path(__file__)), selection_pool="only this 3080 run")
    save(LOCK, official)
    training.package(PACKAGE, LOCK)
    with zipfile.ZipFile(PACKAGE) as z:
        require(z.read(training.EXTRA[-1]) == LOCK.read_bytes(), "package missing lock")
        with zipfile.ZipFile(training.ORIGINAL) as ref:
            require(file_sha(training.ORIGINAL) == training.ORIGINAL_SHA
                    and set(z.namelist()) == set(ref.namelist()) | set(training.EXTRA)
                    and all(z.read(n) == ref.read(n) for n in ref.namelist())
                    and all(z.read(n) == (ROOT / n).read_bytes() for n in training.EXTRA[:-1]), "package drift")
    print(file_sha(LOCK), file_sha(PACKAGE))


def bind():
    require(matches(__file__, load(LOCK)["runner_sha256"]), "3080 runner changed")
    training.LOCK = selector.LOCK = LOCK


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("prepare", "select"))
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    if args.op == "prepare":
        preflight()
    else:
        bind()
        selector.select(args.run.resolve())
