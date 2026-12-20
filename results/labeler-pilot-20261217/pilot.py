"""Can DeepSeek (the cross-eval reader subscription) label recall training pairs? A pilot on R-A1/R-A2's adjudicated
labels (both already used): is it usable, one-sided (conservative or loose: a different cut fixes it), or unable to
tell needed from merely similar. Only counts reach the repository; question and fact text stay in the keeper's
directory.

    python pilot.py selftest
    python pilot.py build  <memory dir>               # <memory dir>/labeler-pilot/pairs.json
    python pilot.py run    <memory dir> [jobs] [who]  # who: deepseek | deepseek-high; resumable; jobs <= 32
    python pilot.py report <memory dir> [who]         # who: deepseek | deepseek-high | gemini | gpt (RUNS)
    python pilot.py blind <memory dir> <who>          # blind-<who>/: SYSTEM.md and 8 blind batches (gemini, gpt)
    python pilot.py merge <memory dir> <who>          # blind-<who>/out/ -> answers-<who>.jsonl; then delete blind-<who>/

Run from the repository root with PYTHONPATH=src;benchmarks. The request goes through benchmarks/shared_reader.py
(QWEN_BASE_URL / QWEN_API_KEY, endpoint checked there, never printed). Groups: needed with a shared rare word,
needed with none (the kind training lacks), decoys (look related, labelled NO), unrelated (a fact from another
workspace in the same script)."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import re
import sys
import threading

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "results/recall-acceptance-20261216"), str(ROOT / "results/round3-check-20261217/scripts")]
import report as r1  # noqa: E402  pooled()
from overlap_auc import auc, tokens  # noqa: E402

MODEL = "deepseek-v4.1-flash-1214"
SETS = (("R-A1", "recall-acceptance-1/R-A1.json", "recall-acceptance-20261216"),
        ("R-A2", "recall-acceptance-2/R-A2.json", "recall-acceptance-20261217"))
QUOTA = {"pos_overlap": 40, "pos_plain": 40, "decoy": 80, "unrelated": 40}
STANDARD = (ROOT / "training/recall/labeling-standard-20261214.md").read_text(encoding="utf-8")
SYSTEM = STANDARD + """

---
你是标注者。下面给你一句用户原话和一条候选记忆，按上面的标准判断这条记忆对这次回复或执行是否有用。
只输出一行 JSON，不写理由：{"verdict": "YES" 或 "NO" 或 "UNCERTAIN", "confidence": 1 到 5 的整数}
confidence 是你对这个判断的把握，5 最有把握。"""
CJK = re.compile(r"[一-鿿]")


def build(memory):
    pools = {g: [] for g in QUOTA}
    for name, path, labels_dir in SETS:
        data = json.loads((Path(memory) / path).read_text(encoding="utf-8"))
        lab = ROOT / "results" / labels_dir
        gold = r1.pooled(json.loads((lab / "labels.json").read_text(encoding="utf-8"))["questions"],
                         json.loads((lab / "pooled.json").read_text(encoding="utf-8")))
        facts = {f["id"]: dict(f, ws=ws["workspace"]) for ws in data["workspaces"] for f in ws["facts"]}
        df = {}
        for f in facts.values():
            for t in tokens(f["content"]):
                df[t] = df.get(t, 0) + 1
        rare = {t for t, n in df.items() if n <= max(1, 0.05 * len(facts))}  # as overlap_auc.report()
        for ws in data["workspaces"]:
            for q in ws["queries"]:
                g, text = gold[q["id"]], q["text"]
                pair = lambda fid: dict(set=name, qid=q["id"], fid=fid, question=text,
                                        fact_title=facts[fid]["title"], fact=facts[fid]["content"])
                for fid in g["yes"]:
                    shared = tokens(text) & tokens(facts[fid]["content"]) & rare
                    pools["pos_overlap" if shared else "pos_plain"].append(pair(fid))
                pools["decoy"] += [pair(fid) for fid in g["decoys"]]
                others = [fid for fid, f in facts.items() if f["ws"] != ws["workspace"]
                          and bool(CJK.search(f["content"])) == bool(CJK.search(text))]
                pools["unrelated"].append(pair(random.Random(f"{name}{q['id']}").choice(others)))
    rng, pairs = random.Random(20261217), []
    for group, want in QUOTA.items():
        picked = rng.sample(pools[group], min(want, len(pools[group])))
        pairs += [dict(p, pair=f"p{len(pairs) + n:03d}", group=group) for n, p in enumerate(picked, 1)]
        print(group, "pool", len(pools[group]), "picked", len(picked))
    out = Path(memory) / "labeler-pilot"
    out.mkdir(exist_ok=True)
    (out / "pairs.json").write_text(json.dumps(pairs, ensure_ascii=False, indent=1), encoding="utf-8")


def prompt(p, order):
    q, f = f"用户原话：\n{p['question']}", f"候选记忆：\n标题：{p['fact_title']}\n正文：{p['fact']}"
    return f"{q}\n\n{f}" if order == "A" else f"{f}\n\n{q}"  # B: the fact first, to see if order moves it


def parse(text):
    """(verdict, confidence) from the reply, or None when it isn't the asked JSON."""
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        obj = json.loads(m.group(0)) if m else None
    except ValueError:
        return None
    if (not isinstance(obj, dict) or obj.get("verdict") not in ("YES", "NO", "UNCERTAIN")
            or type(obj.get("confidence")) is not int or not 1 <= obj["confidence"] <= 5):
        return None
    return obj["verdict"], obj["confidence"]


HIGH = {"enable_thinking": True, "thinking": {"type": "enabled"}, "reasoning_effort": "high", "max_tokens": 16000}
RUNS = {  # who: (answers in the keeper's folder, summary beside this script, label)
    "deepseek": ("answers.jsonl", "summary.json", MODEL),
    "deepseek-high": ("answers-high.jsonl", "summary-deepseek-high.json", MODEL + " (reasoning on, effort high)"),
    "gemini": ("answers-gemini.jsonl", "summary-gemini.json", "gemini (Antigravity subagents)"),
    "gpt": ("answers-gpt.jsonl", "summary-gpt.json", "gpt (Codex)"),
    "fable": ("answers-fable.jsonl", "summary-fable.json", "claude fable 5.2 high (Claude Code subagents)"),
    "qwen": ("answers-qwen.jsonl", "summary-qwen.json", "qwen (Qoder subagents, model undisclosed)"),
}


def run(memory, jobs="32", who="deepseek"):
    import shared_reader as sr
    sr.SYSTEM, sr.MODEL = SYSTEM, MODEL  # answer() reads both at call time
    folder = Path(memory) / "labeler-pilot"
    pairs = json.loads((folder / "pairs.json").read_text(encoding="utf-8"))
    log = folder / RUNS[who][0]
    extra = HIGH if who == "deepseek-high" else None
    done = {(r["pair"], r["order"]) for r in map(json.loads, log.read_text(encoding="utf-8").splitlines())} \
        if log.exists() else set()
    todo = [(p, o) for p in pairs for o in "AB" if (p["pair"], o) not in done]
    lock, failures = threading.Lock(), []

    def ask(item):
        p, order = item
        try:
            got = sr.answer(prompt(p, order), extra=extra)
        except RuntimeError as ex:  # status code only: the endpoint and key are never printed
            with lock:
                failures.append(str(ex))
                if len(failures) >= 3 or str(ex).startswith(("401", "403", "429")):
                    sr.shutdown.set()
            return
        if got is None:
            return
        with lock, log.open("a", encoding="utf-8") as out:
            out.write(json.dumps(dict(pair=p["pair"], order=order, reply=got["answer"], usage=got["usage"]),
                                 ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(min(int(jobs), 32)) as pool:
        list(pool.map(ask, todo))
    print("asked", len(todo), "failed", len(failures), sorted(set(failures))[:3])


def folder(who):
    return HERE / f"blind-{who}"  # git-ignored: set text while an outside labeler works, deleted after merge


def blind(memory, who="gemini"):
    """The same 400 prompts for an outside labeler's subagents (gemini, gpt): random ids, no group, set or label; a pair's two orders in
    different batches (A in batch i % 8, B in (i + 4) % 8). The id key stays in the keeper's directory."""
    pairs = json.loads((Path(memory) / "labeler-pilot/pairs.json").read_text(encoding="utf-8"))
    random.Random(1217).shuffle(pairs)
    ids = random.Random(1218).sample(range(1, 401), 400)
    batches, key = [[] for _ in range(8)], {}
    for i, p in enumerate(pairs):
        for order, b in (("A", i % 8), ("B", (i + 4) % 8)):
            item = f"g{ids.pop():03d}"
            key[item] = [p["pair"], order]
            batches[b].append(dict(id=item, text=prompt(p, order)))
    out = folder(who)
    (out / "in").mkdir(parents=True, exist_ok=True)
    (out / "out").mkdir(exist_ok=True)
    (out / "SYSTEM.md").write_text(SYSTEM, encoding="utf-8")
    for n, batch in enumerate(batches, 1):
        batch.sort(key=lambda x: x["id"])
        (out / f"in/batch-{n}.json").write_text(json.dumps(batch, ensure_ascii=False, indent=1), encoding="utf-8")
    (Path(memory) / f"labeler-pilot/{who}-key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    print("batches", [len(b) for b in batches])


def merge(memory, who="gemini"):
    """out/batch-N.json ({id: {verdict, confidence}}) as answers-<who>.jsonl, the reply kept verbatim."""
    keeper, blind_dir = Path(memory) / "labeler-pilot", folder(who)
    key = json.loads((keeper / f"{who}-key.json").read_text(encoding="utf-8"))
    rows, seen = [], set()
    for n in range(1, 9):
        got = json.loads((blind_dir / f"out/batch-{n}.json").read_text(encoding="utf-8"))
        want = {x["id"] for x in json.loads((blind_dir / f"in/batch-{n}.json").read_text(encoding="utf-8"))}
        assert set(got) == want, f"batch-{n}: ids differ from its input"
        seen |= want
        rows += [dict(pair=key[i][0], order=key[i][1], reply=json.dumps(v, ensure_ascii=False),
                      usage=dict(prompt_tokens=0, completion_tokens=0)) for i, v in got.items()]
    assert seen == set(key)
    (keeper / f"answers-{who}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                                 encoding="utf-8")
    print("merged", len(rows), "unparsed", sum(parse(r["reply"]) is None for r in rows))


def score(rows):
    """YES +confidence, NO -confidence, UNCERTAIN 0; the mean over the two orders ranks a pair."""
    sign = {"YES": 1, "NO": -1, "UNCERTAIN": 0}
    return sum(sign[v] * c for v, c in rows) / len(rows)


def summarize(pairs, answers, model=MODEL):
    by = {}
    for r in answers:
        by.setdefault(r["pair"], {})[r["order"]] = parse(r["reply"])
    out = dict(model=model, groups={}, unparsed=sum(v is None for d in by.values() for v in d.values()))
    scores = {}
    for group in QUOTA:
        mine = [by.get(p["pair"], {}) for p in pairs if p["group"] == group]
        a = [d["A"] for d in mine if d.get("A")]
        both = [d for d in mine if d.get("A") and d.get("B")]
        scores[group] = [score([d["A"], d["B"]]) for d in both]
        out["groups"][group] = dict(n=len(mine), answered=len(a),
                                    **{v.lower(): sum(x[0] == v for x in a) for v in ("YES", "NO", "UNCERTAIN")},
                                    same_both_orders=sum(d["A"][0] == d["B"][0] for d in both), pairs_both=len(both))
    pos = scores["pos_overlap"] + scores["pos_plain"]
    out["auc"] = {k: round(auc(p, n), 3) for k, p, n in (
        ("needed_vs_decoy", pos, scores["decoy"]), ("plain_vs_decoy", scores["pos_plain"], scores["decoy"]),
        ("plain_vs_unrelated", scores["pos_plain"], scores["unrelated"])) if p and n}
    rate = lambda xs, ok: round(sum(map(ok, xs)) / len(xs), 3) if xs else None
    out["cuts"] = [dict(cut=c, plain_yes=rate(scores["pos_plain"], lambda s: s >= c),
                        overlap_yes=rate(scores["pos_overlap"], lambda s: s >= c),
                        decoy_no=rate(scores["decoy"], lambda s: s < c),
                        unrelated_no=rate(scores["unrelated"], lambda s: s < c))
                   for c in sorted({s for v in scores.values() for s in v})]
    g = out["groups"]
    own = (g["pos_plain"]["yes"] / max(1, g["pos_plain"]["answered"]),
           g["decoy"]["no"] / max(1, g["decoy"]["answered"]))
    fits = [c["cut"] for c in out["cuts"] if c["plain_yes"] >= 0.85 and c["decoy_no"] >= 0.90]
    out["reading"] = ("usable at its own verdict" if own[0] >= 0.85 and own[1] >= 0.90 else
                      f"one-sided: a cut passes ({fits[0]} .. {fits[-1]})" if fits else "fails the bar at every cut")
    out["tokens"] = {k: sum(r["usage"][k] for r in answers) for k in ("prompt_tokens", "completion_tokens")}
    return out


def report(memory, who="deepseek"):
    folder = Path(memory) / "labeler-pilot"
    pairs = json.loads((folder / "pairs.json").read_text(encoding="utf-8"))
    answers_file, summary_file, label = RUNS[who]
    answers = list(map(json.loads, (folder / answers_file).read_text(encoding="utf-8").splitlines()))
    out = summarize(pairs, answers, label)
    (HERE / summary_file).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "cuts"}, indent=1))
    for c in out["cuts"]:
        print(c)


def selftest():
    assert parse('{"verdict": "YES", "confidence": 4}') == ("YES", 4)
    assert parse('好的 {"verdict":"NO","confidence":5}') == ("NO", 5)
    assert parse('{"verdict": "MAYBE", "confidence": 3}') is None and parse('{"verdict": "YES"}') is None
    assert parse('{"verdict": "YES", "confidence": 9}') is None and parse("YES") is None
    assert score([("YES", 4), ("NO", 2)]) == 1.0 and score([("UNCERTAIN", 5), ("YES", 5)]) == 2.5
    pairs = [dict(pair=f"p{i}", group=g) for i, g in enumerate(["pos_overlap", "pos_plain", "decoy", "unrelated"])]
    reply = lambda v, c: json.dumps(dict(verdict=v, confidence=c))
    answers = [dict(pair=p["pair"], order=o, reply=reply(*v), usage=dict(prompt_tokens=1, completion_tokens=1))
               for p, v in zip(pairs, [("YES", 5), ("YES", 3), ("NO", 4), ("NO", 5)]) for o in "AB"]
    s = summarize(pairs, answers)
    assert s["reading"] == "usable at its own verdict" and s["auc"]["needed_vs_decoy"] == 1.0, s
    assert s["groups"]["pos_plain"]["same_both_orders"] == 1 and s["tokens"]["prompt_tokens"] == 8
    print("selftest ok")


if __name__ == "__main__":
    dict(selftest=selftest, build=build, run=run, report=report, blind=blind, merge=merge)[sys.argv[1]](*sys.argv[2:])
