"""Does a task message recall the skill that applies to it?

Each skill is stored in an isolated Ledger service as one fact (its name, when to use it), then every message is
recalled and the skills shown in full are compared with the one that applies. One run covers every combination of
  words | models   without a sidecar (the word stream alone), or with the models of --models-from
  zh | en          short records as an agent would write them for a Chinese-speaking user, or the skills' own
                   English descriptions cut to fit a fact
  file | nofile    the fact points to its SKILL.md (the file's name becomes a keyword of every skill), or not
  alone | mixed    the store holds the skills only, or also ordinary facts about the same work
and with models also keeps, for every message and every skill, the cosine, the rank and the judge's two readings,
so that another threshold or a ranking among skills only can be worked out from the file afterwards.
With models it then runs folder/zh and folder/en: the skills lie in the asking agent's own folder (skills.py), the
store holds the ordinary facts, and the skill a recall names is compared with the one that applies.

The result file is written after each combination; a run that stopped goes on from it. Development cases written
by whoever ran them, not an acceptance set.

Kept as a record (2026-12-11): the skill folders (folder/zh, folder/en) were taken out of the service after
skill_hosts.py's comparison, so those two no longer run, and skill-recall-dev.json is not in the repository.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import re
import tempfile
import time

from agents_memory_ledger import client, config, sidecar
from task_recall_dev import configure, request, wait_for_models


def readings(folder: Path, names: dict, messages: list) -> list:
    """For each message, {skill: {cos, rank, strict, generic}} as the sidecar's judge reads every skill."""
    settings = config.load(folder)
    url = sidecar.address(settings)
    store = sidecar.store_id(settings.file(settings.values["storage"]["database"]))
    out = []
    for case in messages:
        seen = {}
        for reading in ("strict", "generic"):
            status, answer = sidecar.send(url, store, "/judge", {
                "query": case["say"], "ids": [int(fact) for fact in names], "k": 0, "min_trust": 0.0,
                "reading": reading}, 120)
            if status != 200:
                raise RuntimeError(f"/judge returned HTTP {status}: {answer}")
            for fact in answer["facts"]:
                row = seen.setdefault(names[str(fact["fact_id"])], {"cos": fact["cos"], "rank": fact["rank"]})
                row[reading] = fact[reading]
        assert len(seen) == len(names) and all(len(row) == 4 for row in seen.values()), seen
        out.append(seen)
    return out


def run(data: dict, records: str, file: bool, mixed: bool, models_from: Path | None, own: bool = False) -> dict:
    with tempfile.TemporaryDirectory(prefix="ledger-skill-recall-") as temp:
        folder = Path(temp)
        if models_from:
            configure(folder, models_from)
        service = client.ensure(folder)

        def add(title: str, content: str, path: Path | None = None) -> str:
            added = request(service, "POST", "/v1/tools/call", {"tool": "fact_store", "args": {
                "action": "add", "origin": "said", "title": title, "content": content, "keywords": [title],
                **({"file": str(path)} if path else {})}})["result"]
            if "fact_id" not in added:
                raise RuntimeError(f"{title} was not stored: {added}")
            return str(added["fact_id"])

        def recall(prompt: str, session: str) -> dict:
            return request(service, "POST", "/v1/recall", {"prompt": prompt, "source": "person", "session_id": session})

        try:
            names = {}
            for name, record in data["skills"].items():
                if own:  # in the folder of "cli", the agent these requests are made as; its record without "Skill x: "
                    path = folder / "skills" / "cli" / name / "SKILL.md"
                    path.parent.mkdir(parents=True)
                    said = re.split("：|: ", record[records], maxsplit=1)[1]
                    path.write_text("\n".join(("---", f"name: {name}", f"description: {said}", "---", "")),
                                    encoding="utf-8")
                    continue
                path = folder / "skills" / name / "SKILL.md"  # every real skill's file has this same name
                if file:
                    path.parent.mkdir(parents=True)
                    path.write_text(name, encoding="utf-8")
                names[add(name, record[records], path if file else None)] = name
            for title, content in data["ordinary"].items() if mixed else ():
                add(title, content)
            semantic = None
            if models_from:
                wait_for_models(service)
                recall(data["messages"][0]["say"], "warm-up")  # the first request after loading is slower
                state = request(service, "GET", "/v1/diagnostics")["semantic"]
                semantic = {key: state.get(key) for key in ("state", "device", "judge_loaded", "facts_indexed")}
            rows = []
            for index, case in enumerate(data["messages"]):
                began = time.perf_counter()
                answer = recall(case["say"], f"message-{index}")
                took = round((time.perf_counter() - began) * 1000)
                shown = re.findall(r"(?m)^- #(\d+) \[", answer["block"])
                listed = re.findall(r"(?m)^\s*#(\d+)=", answer["block"])
                named = [answer["skill"]] if own and answer["skill"] else []
                rows.append({**case, "full": named + [names[fact] for fact in shown if fact in names],
                             "pointers": [names[fact] for fact in listed if fact in names],
                             "ordinary_full": sum(fact not in names for fact in shown),
                             "with_path": len(re.findall(r"(?m)^- #\d+ \[[^\]\n]*\+document ", answer["block"])),
                             "ms": took, "degraded": answer["degraded_reason"], "stages": answer["stages"]})
            scores = readings(folder, names, data["messages"]) if models_from and names else None
        finally:
            client.stop(folder)
    wanted = [row for row in rows if row["skill"]]
    none = [row for row in rows if not row["skill"]]
    return {"summary": {
        "semantic": semantic, "degraded": sum(bool(row["degraded"]) for row in rows),
        "ms_mean": round(sum(row["ms"] for row in rows) / len(rows)), "ms_max": max(row["ms"] for row in rows),
        "skill_lines_in_full": sum(len(row["full"]) for row in rows),
        "lines_with_file_path": sum(row["with_path"] for row in rows),
        "ordinary_lines_in_full": sum(row["ordinary_full"] for row in rows),
        "messages_with_a_skill": len(wanted),
        "right_in_full": sum(row["skill"] in row["full"] for row in wanted),
        "right_first": sum(row["full"][:1] == [row["skill"]] for row in wanted),
        "right_pointer_only": sum(row["skill"] in row["pointers"] and row["skill"] not in row["full"]
                                  for row in wanted),
        "right_absent": sum(row["skill"] not in row["full"] + row["pointers"] for row in wanted),
        "wrong_in_full": sum(len(set(row["full"]) - {row["skill"]}) for row in wanted),
        "messages_without_a_skill": len(none),
        "none_but_some_in_full": sum(bool(row["full"]) for row in none),
    }, "rows": rows, "scores": scores}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models-from", type=Path, help="Existing Ledger data directory supplying local model "
                        "settings; without it only the words combinations run")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "results" / "skill-recall.json")
    args = parser.parse_args()
    data = json.loads(Path(__file__).with_name("skill-recall-dev.json").read_text(encoding="utf-8"))
    done = json.loads(args.out.read_text(encoding="utf-8")) if args.out.is_file() else {}
    for models, records, file, mixed in itertools.product(
            (False, True) if args.models_from else (False,), ("zh", "en"), (True, False), (False, True)):
        key = "/".join(("models" if models else "words", records, "file" if file else "nofile",
                        "mixed" if mixed else "alone"))
        if key not in done:
            done[key] = run(data, records, file, mixed, args.models_from if models else None)
            args.out.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
        print(key, json.dumps(done[key]["summary"], ensure_ascii=False), flush=True)
    for records in ("zh", "en") if args.models_from else ():
        key = f"folder/{records}"
        if key not in done:
            done[key] = run(data, records, False, True, args.models_from, own=True)
            args.out.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
        print(key, json.dumps(done[key]["summary"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
