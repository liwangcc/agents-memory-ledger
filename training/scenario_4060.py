"""Local B2 runner. Keep the 3080 recipe and the diagnostic 4060 B1 run read-only."""
import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
import sys
from unittest.mock import patch

import scenario_pipeline as flow
from scenario_keywords import load, require
from v4_data import file_sha

LOCAL = flow.b1.training.LOCK
LOCK = flow.B2 / "selection-lock-4060-20261218.json"
BUDGET = flow.B2 / "live-4060.json"
DEVICE = "NVIDIA GeForce RTX 4060 Laptop GPU"


@contextmanager
def local_recipe():
    official = flow.verify_prior()
    local = load(LOCAL)
    require(file_sha(LOCAL) == official["replaces_diagnostic_sha256"], "changed hardware reference")
    for key in ("inputs", "policy", "trainer_files", "local_files", "scorer", "seed", "live",
                "live_sha256", "baseline_sha256", "jdev_sha256", "c68"):
        require(local[key] == official[key], f"B1 mismatch: {key}")
    require(local["trainer_device"] == official["scorer"]["device"] == DEVICE and
            local["trainer_versions"] == official["scorer"]["versions"], "wrong local environment")
    original_files = flow.files
    official_lock = flow.b1.LOCK

    def files():
        return original_files() | {flow.rel(path): file_sha(path) for path in
                                   (Path(__file__).resolve(), official_lock)}

    # The pipeline reads its prior trainer profile from b1.LOCK. Only switch this process,
    # after checking both manifests. Neither run contributes a checkpoint to B2.
    with (patch.object(flow.b1, "LOCK", LOCAL), patch.object(flow, "files", files),
          patch.object(flow, "LOCK", LOCK), patch.object(flow.fit, "LOCK", LOCK),
          patch.object(flow, "BUDGET", BUDGET)):
        require(flow.verify_prior() == local, "profile not bound")
        yield local


def fit(run, digest):
    import train
    require(file_sha(LOCK) == digest, "wrong local lock")
    lock = flow.verify_lock()
    require(flow.s.environment() == lock["scorer"] and lock["trainer_device"] == DEVICE,
            "local environment drift")
    train.set_seed(0)
    material = flow.fit.checked(flow.s.BASE, lock)
    run.mkdir(parents=True, exist_ok=False)
    with (run / "train.log").open("x", encoding="utf-8") as log, redirect_stdout(log), redirect_stderr(log):
        flow.fit.train_fresh(flow.s.BASE, run, lock, *material)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="op", required=True)
    cmd.add_parser("preflight")
    freeze = cmd.add_parser("freeze")
    for name in ("seal_sha", "pairs_sha", "features_sha"):
        freeze.add_argument(name)
    fresh = cmd.add_parser("fresh")
    fresh.add_argument("run", type=Path)
    fresh.add_argument("lock_sha")
    cmd.add_parser("select").add_argument("run", type=Path)
    with local_recipe() as local:
        if sys.argv[1:2] == ["gate"]:
            import scenario_gate_b2
            del sys.argv[1]
            return scenario_gate_b2.main()
        args = parser.parse_args()
        if args.op == "preflight":
            from v4_data import check_base
            check_base(flow.s.BASE)
            require(flow.s.environment() == local["scorer"], "wrong WSL device or dependencies")
            print(local["scorer"], "seed", local["seed"], "runner", file_sha(Path(__file__)))
        elif args.op == "freeze":
            require(not flow.B2.joinpath("selection-lock.json").exists(), "another trainer already frozen")
            flow.freeze(args.seal_sha, args.pairs_sha, args.features_sha)
        elif args.op == "fresh":
            fit(args.run, args.lock_sha)
        else:
            flow.select(args.run)


if __name__ == "__main__":
    sys.exit(main())
