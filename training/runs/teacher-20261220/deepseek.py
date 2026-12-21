"""DeepSeek on the subscription as the ranking teacher: one request per question, four reasoning settings at once.

Run from the repo root: deepseek.py <questions> [tag] [model]. The tag is "" for the LoCoMo batches or "jdev-" for
the ones jdev.py makes. Finished questions are kept in work/<tag>deepseek-<arm>/raw.jsonl and skipped on a rerun.
Each arm ends as work/<tag>deepseek-<arm>/answer-00.json for teacher.py or jdev.py to score.
"""
import collections
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path[:0] = ["benchmarks", "src"]
import shared_reader as sr

WORK = Path(__file__).resolve().parent / "work"
# The wording the Claude and Gemini subagents got, less the file handling. They read 20 questions in one context.
SYSTEM = (
    "You are ranking memory candidates for retrieval quality. The user message has one question and numbered "
    "candidate records from one long two-person conversation. Each record starts with the date it was said, then "
    "the speaker; some end with a short restatement. Pick the 5 candidates most likely to be the record that "
    "contains the evidence needed to answer the question, best first. The record that actually states the answer "
    "beats one that only mentions the same topic. For \"when\" questions, the evidence is the record where the "
    "event is told, and its date and relative words (\"last week\", \"yesterday\") are what fix the answer. Always "
    "give exactly 5 distinct numbers, even if you are unsure. Reply with only a JSON list of the 5 candidate "
    "numbers, e.g. [7, 2, 19, 4, 11]."
)
FACTS = (
    "The user message has something a person said to their AI assistant, then numbered facts from the assistant's "
    "memory store. Rank the facts by how much the assistant needs them to handle what was said, best first. A fact "
    "that states what the message needs beats one that only shares its topic. Reply with only a JSON list of up to "
    "5 distinct fact numbers, e.g. [7, 2, 19, 4, 11]."
)
PROMPTS = {"": SYSTEM, "jdev-": FACTS, "long-": SYSTEM, "plain-": SYSTEM}


def think(effort):  # the 2026-12-17 labeler pilot's body, with the effort varied
    return {"enable_thinking": True, "thinking": {"type": "enabled"}, "reasoning_effort": effort, "max_tokens": 16000}


ARMS = {"off": {"max_tokens": 64}, "low": think("low"), "high": think("high"), "max": think("max")}


def parse(text, count):
    """The last bracketed list of numbers in the reply. Empty when a number is not one of the candidates."""
    found = re.findall(r"\[([\d,\s]+)\]", text)
    numbers = list(dict.fromkeys(int(n) for n in re.findall(r"\d+", found[-1]))) if found else []
    return numbers[:5] if all(1 <= n <= count for n in numbers) else []


assert parse("first [3], then [7, 2, 19, 4, 11]", 20) == [7, 2, 19, 4, 11] and parse("[7, 99]", 20) == []


def ask(arm, q):
    records = "\n".join(f"[{c['n']}] {c['text']}" for c in q["candidates"])
    try:
        return arm, q, sr.answer(f"Question: {q['question']}\n\nCandidates:\n{records}", extra=ARMS[arm])
    except (RuntimeError, ValueError) as ex:
        if str(ex).startswith(("401", "403", "429")) or isinstance(ex, ValueError):
            sr.shutdown.set()  # an access problem is reported, not worked around
        return arm, q, {"error": str(ex)}


def main(limit, tag="", model="deepseek-v4.1-flash-1214"):
    sr.SYSTEM, sr.MODEL = PROMPTS[tag], model
    questions = [q for p in sorted(WORK.glob(tag + "batch-*.json")) for q in json.loads(p.read_bytes())][:limit]
    done, errors = {arm: {} for arm in ARMS}, collections.Counter()
    for arm in ARMS:
        raw = WORK / f"{tag}deepseek-{arm}/raw.jsonl"
        raw.parent.mkdir(exist_ok=True)
        for line in raw.read_text(encoding="utf-8").splitlines() if raw.exists() else ():
            row = json.loads(line)
            assert row["model"] == model, "another model's answers are in " + str(raw)
            done[arm][row["id"]] = row
    jobs = [(arm, q) for q in questions for arm in ARMS if q["id"] not in done[arm]]
    with ThreadPoolExecutor(32) as pool:
        for future in as_completed([pool.submit(ask, arm, q) for arm, q in jobs]):
            arm, q, got = future.result()
            if not got or "error" in got:
                errors[arm, (got or {}).get("error", "stopped")] += 1
                continue
            row = dict(id=q["id"], model=model, ranked=parse(got["answer"], len(q["candidates"])), **got)
            done[arm][q["id"]] = row
            with (WORK / f"{tag}deepseek-{arm}/raw.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    for arm, rows in done.items():
        (WORK / f"{tag}deepseek-{arm}/answer-00.json").write_text(json.dumps({i: r["ranked"] for i, r in rows.items()}))
        used = [sum(r["usage"][k] for r in rows.values()) for k in ("prompt_tokens", "completion_tokens")]
        print(arm, "answered", len(rows), "unreadable", sum(not r["ranked"] for r in rows.values()),
              "cut off", sum(r["finish"] == "length" for r in rows.values()), "tokens in/out", *used)
    print("errors", dict(errors))


if __name__ == "__main__":
    main(int(sys.argv[1]), *sys.argv[2:])
