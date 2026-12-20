"""Read only public benchmark data. One stateless request per distinct input.

Run a single instance. Full remote inference is opt-in via --run.
"""

import argparse
import hashlib
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlsplit

import requests
from locomo_local import prepare
from locomo_reader import score

MODES = ("ledger", "hindsight-local", "mem0-plus", "mem0", "claudemem")
MODEL = "deepseek-v4.1-flash-1017"
SYSTEM = "Use only the notes. Give a short answer with no explanation. If unsupported, reply UNKNOWN."
OUT = Path("results/full-local")
CROSS16 = Path("results/cross-local-2b-20261216")
ROUND = "cross12"
thread = threading.local()
shutdown = threading.Event()


def use_cross16(modes=None):
    """Second cross-evaluation: the three Ledger profiles the 3080 retrieved and the peers' archived retrieval,
    read by a newer DeepSeek snapshot (the first round's reader is gone). modes limits which rows are read."""
    global MODES, MODEL, OUT, ROUND
    every = ("ledger", "ledger-2b-bf16", "ledger-2b-int8") + MODES[1:]
    MODES = tuple(modes.split(",")) if modes else every
    assert set(MODES) <= set(every) | {m + "-fill5" for m in every[:3]}, MODES
    MODEL, OUT, ROUND = "deepseek-v4.1-flash-1214", CROSS16 / "reader", "cross16"


def retrieved(name, mode):
    """A retrieval receipt: this round's Ledger profiles under CROSS16/3080 (filled-to-five ones under CROSS16/fill5,
    built by cross16_fill.py), everything else as archived."""
    if ROUND == "cross16" and mode.endswith("-fill5"):
        return CROSS16 / "fill5" / name
    if ROUND == "cross16" and mode.startswith("ledger"):
        return CROSS16 / "3080" / mode / name
    return Path("results/full-local" if name.startswith("lme-") else "results") / name


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source(dataset):
    data = Path(dataset).read_bytes()
    if digest(data) != "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4":
        raise ValueError("unexpected LoCoMo version")
    return json.loads(data)


def locomo_jobs(data, modes=None):
    for i, sample in enumerate(data):
        fixture = prepare(sample)
        facts = {f["id"]: f["content"] for f in fixture["facts"]}
        for mode in modes or MODES:
            retrieval = "ledger" if mode == "none" else mode
            file = retrieved(f"locomo-dated-{i}-{retrieval}.json", retrieval)
            if not file.exists():
                continue
            try:
                receipt = json.loads(file.read_bytes())
            except json.JSONDecodeError:
                continue
            for row, q in zip(receipt["rows"], fixture["queries"], strict=True):
                assert all(row[k] == q[j] for k, j in (("qid", "id"), ("gold", "gold"), ("category", "category")))
                ids = [] if mode == "none" else row["shown"]
                assert len(set(ids)) == len(ids) <= 5
                notes = "\n".join(facts[k] for k in ids)
                qa = sample["qa"][int(q["id"])]
                prompt = f"Notes:\n{notes}\nQuestion: {q['text']}"
                yield f"locomo-{i}-{mode}", row["qid"], prompt, qa.get("answer") if q["category"] != 5 else None


def lme_jobs(data):
    for mode in MODES:
        path = retrieved(f"lme-{mode}.jsonl", mode)
        if not path.exists():
            continue
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        if len(rows) < len(data):
            continue
        for c, row in zip(data, rows, strict=True):
            assert c["qid"] == row["qid"] and row["count"] == len(c["facts"])
            ids = row["shown"]
            assert len(ids) == len(set(ids)) <= 5
            notes = "\n".join(c["facts"][k] for k in ids)
            prompt = f"Notes:\n{notes}\nQuestion date: {c['date']}\nQuestion: {c['q']}"
            yield f"lme-qa-{mode}", c["qid"], prompt, None if c["abstain"] else c["answer"]


def judge_jobs(data, script):
    # Extract only the two prompt constants. Do not import or execute the upstream script.
    import ast

    raw = Path(script).read_bytes()
    assert digest(raw) == "ecce9c4c79dc89d99534ac17b383a5cbb5b9f0c69ee98adaf0684742e3d95251"
    prompts = [
        n.value
        for n in ast.walk(ast.parse(raw))
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.count("{}") == 3
    ]
    (update,) = [t for t in prompts if "updated answer" in t]
    (refuse,) = [t for t in prompts if "an unanswerable question" in t]
    for mode in MODES:
        path = OUT / f"lme-qa-{mode}.json"
        if not path.exists():
            continue
        answers = json.loads(path.read_bytes())
        assert answers["model"] == MODEL
        for c, r in zip(data, answers["rows"], strict=True):
            assert r["qid"] == c["qid"]
            prompt = (refuse if c["abstain"] else update).format(c["q"], c["answer"], r["answer"])
            yield f"lme-grade-{mode}", c["qid"], prompt, None


def key(prompt, judge=False):
    return digest((MODEL + "\n" + ("judge-10" if judge else SYSTEM) + "\n" + prompt).encode())


def answer(prompt, judge=False, extra=None):
    """extra: request-body fields that replace the defaults (results/labeler-pilot-20261217 turns reasoning on)."""
    if not hasattr(thread, "client"):
        thread.client = requests.Session()
    body = {
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        "model": MODEL,
        "max_tokens": 96,
        "temperature": 0,
        "enable_thinking": False,
        "thinking": {"type": "disabled"},
    }
    if judge:
        body["messages"] = body["messages"][1:]
        body["max_tokens"] = 10
    body.update(extra or {})
    base = os.environ["QWEN_BASE_URL"].rstrip("/")
    url = urlsplit(base)
    if (url.scheme, url.path, url.query, url.port) != ("https", "/compatible-mode/v1", "", None) or not (
        url.hostname or ""
    ).endswith(".aliyuncs.com"):
        raise ValueError("unexpected subscription endpoint")
    error = "incomplete response"
    for attempt in range(5):
        if shutdown.is_set():
            return None
        try:
            r = thread.client.post(
                base + "/chat/completions",
                json=body,
                timeout=(10, 70),
                headers={"Authorization": "Bearer " + os.environ["QWEN_API_KEY"]},
                allow_redirects=False,
            )
            if r.status_code == 200:
                obj = r.json()
                choice = obj["choices"][0]
                if obj["model"] != MODEL:
                    raise RuntimeError("unexpected reader model")
                result = choice["message"].get("content")
                if result and choice["finish_reason"] in ("stop", "length"):
                    return {
                        "answer": result.strip(),
                        "finish": choice["finish_reason"],
                        "usage": {k: obj["usage"][k] for k in ("prompt_tokens", "completion_tokens")},
                    }
                error = "empty response"
            else:
                error = str(r.status_code)
                if r.status_code == 429:
                    code = r.json().get("error", {}).get("code", "")
                    error += " " + str(code)[:60]
                    if "quota" in error.lower() or "allocation" in error.lower():
                        break
                elif r.status_code < 500 and r.status_code != 408:
                    break
        except (requests.RequestException, KeyError, ValueError, IndexError) as ex:
            error = type(ex).__name__
        shutdown.wait(2 ** (attempt + 1) + random.random())
    raise RuntimeError(error)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--run", action="store_true")
    p.add_argument("--watch", action="store_true")
    p.add_argument("--lme", action="store_true")
    p.add_argument("--pointers", action="store_true")
    p.add_argument("--control", choices=("none", "bge"))
    p.add_argument("--judge-script", type=Path, help="Path to LongMemEval evaluate_qa.py, scoring phase only")
    p.add_argument("--jobs", type=int, default=7, choices=range(1, 33))
    p.add_argument("--round", choices=("cross12", "cross16"), default="cross12")
    p.add_argument("--modes", help="cross16 only: comma-separated rows to read, all by default")
    args = p.parse_args()
    judge = args.judge_script is not None
    if args.round == "cross16":
        assert not args.pointers
        use_cross16(args.modes)
    if args.pointers:
        from pointer_diagnostics import pointer_jobs

        assert not (args.lme or judge or args.control)
        data = source(args.data)
        generate = pointer_jobs
        expected = 4
    elif args.control:
        assert not (args.lme or judge)
        data = source(args.data)

        def generate(samples):
            return locomo_jobs(samples, [args.control])

        expected = len(data)
    elif args.lme or judge:
        from lme_cases import cases

        data = cases(args.data)
        generate = (lambda d: judge_jobs(d, args.judge_script)) if judge else lme_jobs
        expected = len(MODES)
    else:
        data = source(args.data)
        generate = locomo_jobs
        expected = len(MODES) * len(data)
    OUT.mkdir(exist_ok=True, parents=True)
    cache = {}
    if args.cache.exists():
        for line in args.cache.read_text(encoding="utf8").splitlines():
            obj = json.loads(line)
            cache[obj.pop("key")] = obj
    print("cache", len(cache), flush=True)
    last = None
    while True:
        work = list(generate(data))
        pending = {key(pr, judge): pr for _, _, pr, _ in work if key(pr, judge) not in cache}
        if last != (len(work), len(pending)):
            print("ready", len(work), "requests pending", len(pending), time.ctime(), flush=True)
            last = (len(work), len(pending))
        if pending and args.run:
            with ThreadPoolExecutor(max_workers=args.jobs) as pool, args.cache.open("a", encoding="utf8") as dest:
                waiting = {pool.submit(answer, pr, judge): k for k, pr in pending.items()}
                failures = []
                for f in as_completed(waiting):
                    try:
                        k = waiting[f]
                        response = f.result()
                        if response:
                            cache[k] = response
                            dest.write(json.dumps(dict(key=k, **response)) + "\n")
                            dest.flush()
                            if len(cache) % 100 == 0:
                                print("saved", len(cache), time.ctime(), flush=True)
                    except RuntimeError as ex:
                        failures.append(str(ex))
                        if len(failures) >= 3 or str(ex).startswith(("401", "403", "429")):
                            shutdown.set()
                if failures:
                    print("failed", len(failures), failures[:3], flush=True)
        grouped = {}
        for name, qid, pr, gold in work:
            k = key(pr, judge)
            group = grouped.setdefault(name, [])
            if k not in cache:
                group.append(None)
                continue
            row = dict(qid=qid, key=k, **cache[k])
            if judge:
                assert row["answer"].lower().strip().rstrip(".!") in ("yes", "no"), row
                row["correct"] = row["answer"].lower().startswith("yes")
            else:
                row["abstain"] = row["answer"].strip().upper().rstrip(".!") == "UNKNOWN"
            if gold is not None:
                row["f1"] = score(row["answer"], gold)
            group.append(row)
        for name, rows in grouped.items():
            if None not in rows:
                file = OUT / (name + ".json")
                if file.exists():
                    assert json.loads(file.read_bytes()) == {"model": MODEL, "rows": rows}, f"mismatched receipt {file}"
                else:
                    temp = file.with_suffix(".tmp")
                    temp.write_text(json.dumps({"model": MODEL, "rows": rows}, ensure_ascii=False), encoding="utf8")
                    temp.replace(file)
        if shutdown.is_set():
            raise SystemExit(1)
        if not args.watch or (len(grouped) == expected and not pending):
            break
        time.sleep(12)


if __name__ == "__main__":
    main()
