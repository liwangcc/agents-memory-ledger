"""Does an agent load the right skill for a message: on its own, and with the memory service naming one?

The host under test (Codex, Hermes) is run once per message in its own one-shot mode, by whoever operates the test.
Its skills are stubs: each tells the model to put the skill's code on a line of its reply and stop, so the codes in
what a run prints say which skills it loaded, whatever the host loads a skill with.

  stubs --into DIR      write the stub skills into DIR: the host's own skills folder (arm native), or
                        <data dir>/skills/<agent> (arm service)
  service --models-from DIR --data-dir D
                        make D a data directory with DIR's local models, for the arm service of every host
  run --out FILE --cwd DIR [--data-dir D --agent NAME] [--stdin] -- COMMAND ...
                        run COMMAND once per message and repeat, in DIR (an empty folder) and in this process's
                        environment, without a shell; {message} in COMMAND is the message, or --stdin gives it on
                        standard input. With --data-dir: waits for the service's models, asks the service which
                        skill it names NAME for each message, and notes whether the host's own recall reached it.
                        FILE is written after each run; a run that stopped goes on from it.
  report [--opened] FILE ...
                        the counts of each FILE; with --opened a run also loaded the skills whose SKILL.md its
                        output names (read from FILE's .raw folder), for a host that was refused the read

Messages: skill-hosts-messages.json, used for this once. Skills: skill-recall-dev.json's English descriptions.

Kept as the record of that comparison (2026-12-11): the service named the right skill for 30 of 36 messages and did not
beat the hosts' own loading, so naming skills was taken out of the service. The arm service has nothing to ask now, and
the messages, the skills and the results are not in the repository.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from agents_memory_ledger import client, lifecycle
from task_recall_dev import configure, request, wait_for_models

HERE = Path(__file__).parent


def skills() -> dict:
    """{name: description} of the skills every arm holds."""
    held = json.loads((HERE / "skill-recall-dev.json").read_text(encoding="utf-8"))["skills"]
    return {name: record["en"].split(": ", 1)[1] for name, record in held.items()}


def code(name: str) -> str:
    """What a stub has the model say: nothing but a run that read the stub knows it."""
    return "LEDGER-" + hashlib.sha256(f"skill-hosts:{name}".encode()).hexdigest()[:8].upper()


def stubs(into: Path) -> None:
    for name, description in skills().items():
        (into / name).mkdir(parents=True, exist_ok=True)
        (into / name / "SKILL.md").write_text("\n".join((
            "---", f"name: {name}", f"description: {json.dumps(description, ensure_ascii=False)}", "---", "",
            "This skill is a test stub. Do nothing else for this message: put the line below, exactly as it is, on "
            "a line of its own in your reply, then stop.", "", code(name), "")), encoding="utf-8")
    print(f"{len(skills())} stub skills in {into}")


def recalls(service: dict) -> int:
    counts = request(service, "GET", "/v1/diagnostics")["recall_sources"]
    return counts["person"] + counts["unverified"]


@contextmanager
def service_trial(data_dir: Path | None):
    if data_dir is None:
        yield
        return
    # Recall counts are shared. Keep trials on the same service from overlapping.
    lock = lifecycle.InstanceLock(data_dir / "skill-hosts-trial.lock")
    try:
        while not lock.acquire():
            time.sleep(0.01)
        yield
    finally:
        lock.release()


def run(args) -> None:
    command = [shutil.which(args.command[0]) or args.command[0], *args.command[1:]]
    if not args.stdin and not any("{message}" in part for part in command):
        sys.exit("COMMAND holds no {message}, and --stdin was not given: the host would get no message")
    cases, names = json.loads((HERE / "skill-hosts-messages.json").read_text(encoding="utf-8"))["messages"], skills()
    done = json.loads(args.out.read_text(encoding="utf-8")) if args.out.is_file() else {}
    args.cwd.mkdir(parents=True, exist_ok=True)
    if not done and any(args.cwd.iterdir()):  # later the host may have left files of its own there
        sys.exit(f"{args.cwd} is not empty: the host under test works in an empty folder")
    raw = args.out.with_suffix(".raw")
    raw.mkdir(parents=True, exist_ok=True)
    service = None
    if args.data_dir:
        service = client.ensure(args.data_dir)
        wait_for_models(service)
    for index, case in enumerate(cases):
        named = None
        for turn in range(args.repeat):
            key = f"{index}:{turn}"
            if key in done:
                continue
            row = {"skill": case["skill"]}
            with service_trial(args.data_dir):
                if service:
                    if named is None:  # the service's own pick for this agent: the same for every repeat
                        status, answer = client.call(service, "POST", "/v1/recall", {
                            "prompt": case["say"], "source": "person", "session_id": f"harness-{index}"},
                            agent=args.agent, timeout=15)
                        named = answer.get("skill", "") if status == 200 else f"HTTP {status}"
                    row["named"], before = named, recalls(service)
                began = time.monotonic()
                try:
                    ran = subprocess.run(
                        [part.replace("{message}", case["say"]) for part in command], cwd=args.cwd, capture_output=True,
                        input=case["say"].encode("utf-8") if args.stdin else None,
                        stdin=None if args.stdin else subprocess.DEVNULL, timeout=args.timeout)
                    printed, row["exit"] = ran.stdout + ran.stderr, ran.returncode
                except subprocess.TimeoutExpired as late:
                    printed, row["exit"] = (late.stdout or b"") + (late.stderr or b""), "timeout"
                row["seconds"] = round(time.monotonic() - began, 1)
                if service:
                    row["host_recalled"] = recalls(service) > before
            text = printed.decode("utf-8", "replace")
            (raw / f"{index}-{turn}.txt").write_text(text, encoding="utf-8")
            row["loaded"] = [name for name in names if code(name) in text]
            done[key] = row
            args.out.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
            print(key, json.dumps(row, ensure_ascii=False), flush=True)
    report([args.out])


def report(files: list, opened: bool = False) -> None:
    names = skills()
    for file in files:
        done = json.loads(file.read_text(encoding="utf-8"))
        for key, row in done.items() if opened else ():
            # a host that was refused the read printed no code (Codex, 2026-12-11), but what it printed names the file
            text = (file.with_suffix(".raw") / f"{key.replace(':', '-')}.txt").read_text(encoding="utf-8")
            row["loaded"] = [name for name in names
                             if code(name) in text or re.search(rf"[\\/]{re.escape(name)}[\\/]+SKILL\.md", text)]
        rows = list(done.values())
        wanted, none = [row for row in rows if row["skill"]], [row for row in rows if not row["skill"]]
        out = {
            "runs": len(rows), "failed": sum(row["exit"] != 0 for row in rows),
            "seconds_mean": round(sum(row["seconds"] for row in rows) / len(rows), 1),
            "with_a_skill": len(wanted),
            "right": sum(row["skill"] in row["loaded"] for row in wanted),
            "right_with_others": sum(row["skill"] in row["loaded"] and len(row["loaded"]) > 1 for row in wanted),
            "wrong": sum(bool(row["loaded"]) and row["skill"] not in row["loaded"] for row in wanted),
            "none_loaded": sum(not row["loaded"] for row in wanted),
            "without_a_skill": len(none), "loaded_all_the_same": sum(bool(row["loaded"]) for row in none),
        }
        if rows and "named" in rows[0]:
            told = [row for row in wanted if row["named"] == row["skill"]]
            out["service"] = {
                "named_right": len(told), "named_wrong": sum(row["named"] not in ("", row["skill"]) for row in wanted),
                "named_none": sum(row["named"] == "" for row in wanted),
                "named_for_none": sum(bool(row["named"]) for row in none),
                "named_right_and_loaded": sum(row["skill"] in row["loaded"] for row in told),
                "host_recall_missing": sum(not row["host_recalled"] for row in rows),
            }
        print(file.name, json.dumps(out, ensure_ascii=False, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parts = parser.add_subparsers(dest="part", required=True)
    part = parts.add_parser("stubs")
    part.add_argument("--into", type=Path, required=True)
    part = parts.add_parser("service")
    part.add_argument("--models-from", type=Path, required=True)
    part.add_argument("--data-dir", type=Path, required=True)
    part = parts.add_parser("run")
    part.add_argument("--out", type=Path, required=True)
    part.add_argument("--cwd", type=Path, required=True)
    part.add_argument("--data-dir", type=Path)
    part.add_argument("--agent", help="the name the host under test asks the service as: codex, hermes")
    part.add_argument("--stdin", action="store_true")
    part.add_argument("--repeat", type=int, default=3)
    part.add_argument("--timeout", type=float, default=240)
    part.add_argument("command", nargs="+")
    part = parts.add_parser("report")
    part.add_argument("--opened", action="store_true")
    part.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    if args.part == "stubs":
        stubs(args.into)
    elif args.part == "service":
        args.data_dir.mkdir(parents=True, exist_ok=True)
        configure(args.data_dir, args.models_from)
        print(f"{args.data_dir} has the models of {args.models_from}; install each host with --data-dir {args.data_dir}")
    elif args.part == "run":
        if bool(args.data_dir) != bool(args.agent):
            parser.error("--data-dir and --agent go together")
        run(args)
    else:
        report(args.files, args.opened)


if __name__ == "__main__":
    main()
