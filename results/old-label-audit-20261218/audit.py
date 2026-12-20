"""Old training labels under the 2026-12-18 standard: 300 pairs drawn stratified from B2 train and task-v2 train,
checked blind by GPT and Qwen with the rule the labeler pilot found (writer YES kept unless the checker says NO;
writer NO kept only if the checker also says NO). The old label plays the writer. 30 pilot pairs with a settled
answer ride along as exams, 5 per batch. Text stays in git-ignored blind-<who>/ and the keeper's directory; only
counts land here.

    python audit.py selftest
    python audit.py build  <memory dir>          # sample + keeper key; blind-gpt/ and blind-qwen/ (6 batches of 55)
    python audit.py merge  <memory dir> <who>    # blind-<who>/out/ -> keeper answers-<who>.json; then delete blind-<who>/
    python audit.py report <memory dir>          # summary.json here; review sheet in the keeper's directory

Add `generic` after these arguments for the second pass (2026-12-18): every task-v2 generic negative (train and dev),
64 generic positives as cover, the same exams, 8 batches; blind-generic-<who>/, keeper label-audit/generic/.

Run from the repository root with PYTHONPATH=src;benchmarks."""
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "results/labeler-pilot-20261217"))
import pilot  # noqa: E402  STANDARD, SYSTEM tail, parse, RUNS

ADDENDUM = (ROOT / "training/recall/labeling-standard-addendum-20261218.md").read_text(encoding="utf-8")
SYSTEM = pilot.STANDARD + "\n\n---\n\n" + ADDENDUM + pilot.SYSTEM[len(pilot.STANDARD):]
WHO = ("gpt", "qwen")
B2_EACH, TASK_EACH = 38, 13  # 4 x 38 -> 150 after trim; 12 x 13 -> 150 after trim
EXAMS = {"pos_plain": 10, "pos_overlap": 5, "decoy": 10, "unrelated": 5}


def keeper(memory, run):
    out = Path(memory) / "label-audit" / ("" if run == "sample" else run)
    out.mkdir(parents=True, exist_ok=True)
    return out


def blind_dir(who, run):
    return HERE / (f"blind-{who}" if run == "sample" else f"blind-{run}-{who}")


def text(q, fact):
    return f"用户原话：\n{q}\n\n候选记忆：\n{fact}"


def stratified(pool, strata, each, total, rng):
    picked = []
    for s in sorted(set(strata(p) for p in pool)):
        mine = [p for p in pool if strata(p) == s]
        picked += rng.sample(mine, min(each, len(mine)))
    rng.shuffle(picked)
    return sorted(picked[:total], key=lambda p: p["stratum"])  # the few over the total drop at random


def sample(rng):
    b2 = [json.loads(line) for line in (ROOT / "training/recall/scenario-v1/b2/pairs.jsonl").open(encoding="utf-8")]
    b2 = [dict(src="b2", ref=r["key"], q=r["q"], fact=r["doc"], writer="YES" if r["y"] else "NO",
               stratum=f"b2/{r['key'].split('/')[1][0]}/{'yes' if r['y'] else 'no'}")
          for r in b2 if r["split"] == "train"]
    rows = [json.loads(line) for line in (ROOT / "training/recall/task-v2/reviewed/rows.jsonl").open(encoding="utf-8")]
    task = [dict(src="task-v2", ref=f"{r['id']}/{side}", q=r[side], fact=r["fact"], writer=side.upper(),
                 stratum=f"task/{r['kind']}/{side}") for r in rows if r["split"] == "train" for side in ("yes", "no")]
    return (stratified(b2, lambda p: p["stratum"], B2_EACH, 150, rng)
            + stratified(task, lambda p: p["stratum"], TASK_EACH, 150, rng))


def generic(rng):
    rows = [json.loads(line) for line in (ROOT / "training/recall/task-v2/reviewed/rows.jsonl").open(encoding="utf-8")]
    rows = [r for r in rows if r["kind"] == "generic"]
    pair = lambda r, side: dict(src="task-v2", ref=f"{r['id']}/{side}", q=r[side], fact=r["fact"], writer=side.upper(),
                                stratum=f"generic/{r['split']}/{side}")
    return ([pair(r, "no") for r in rows]
            + [pair(r, "yes") for r in rng.sample([r for r in rows if r["split"] == "train"], 64)])


RUNS = {"sample": (6, sample), "generic": (8, generic)}  # run: (batches, audit items)


def exams(memory, rng):
    """Pilot pairs not disputed and answered right (order A) by at least four of the five labelers."""
    folder = Path(memory) / "labeler-pilot"
    pairs = json.loads((folder / "pairs.json").read_text(encoding="utf-8"))
    review = json.loads((ROOT / "results/labeler-pilot-20261217/user-review.json").read_text(encoding="utf-8"))
    disputed = {k for k, r in review.items() if r["user"] != r["adjudicated"]}
    right, group_of = {}, {p["pair"]: p["group"] for p in pairs}
    for who in ("deepseek", "gemini", "gpt", "fable", "qwen"):
        for line in (folder / pilot.RUNS[who][0]).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            got = pilot.parse(r["reply"])
            gold = "YES" if group_of[r["pair"]].startswith("pos") else "NO"
            if r["order"] == "A" and got and got[0] == gold:
                right[r["pair"]] = right.get(r["pair"], 0) + 1
    out = []
    for group, n in EXAMS.items():
        pool = [p for p in pairs if p["group"] == group and p["pair"] not in disputed and right.get(p["pair"], 0) >= 4]
        out += [dict(src="exam", ref=p["pair"], q=p["question"], fact=p["fact"],
                     writer="YES" if group.startswith("pos") else "NO", stratum=f"exam/{group}")
                for p in rng.sample(pool, n)]
    return out


def layout(audit, exam, rng, batches):
    """Audit and exam items dealt round-robin into batches, each shuffled; returns [[item, ...], ...]."""
    audit, exam = audit[:], exam[:]
    rng.shuffle(audit)
    rng.shuffle(exam)
    out = [audit[i::batches] + exam[i::batches] for i in range(batches)]
    for b in out:
        rng.shuffle(b)
    return out


def build(memory, run="sample"):
    batches, audit_items = RUNS[run]
    rng = random.Random(20261218)
    items = audit_items(rng) + exams(memory, rng)
    for n, it in enumerate(items, 1):
        it["item"] = f"a{n:03d}"
    (keeper(memory, run) / "items.json").write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    for who in WHO:  # same items, different ids and order per checker
        r = random.Random(f"{who}1218{'' if run == 'sample' else run}")
        ids = r.sample(range(100, 1000), len(items))
        key, out = {}, blind_dir(who, run)
        (out / "in").mkdir(parents=True, exist_ok=True)
        (out / "out").mkdir(exist_ok=True)
        (out / "SYSTEM.md").write_text(SYSTEM, encoding="utf-8")
        for n, batch in enumerate(layout([i for i in items if i["src"] != "exam"],
                                         [i for i in items if i["src"] == "exam"], r, batches), 1):
            rows = []
            for it in batch:
                bid = f"x{ids.pop()}"
                key[bid] = it["item"]
                rows.append(dict(id=bid, text=text(it["q"], it["fact"])))
            (out / f"in/batch-{n}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        (keeper(memory, run) / f"{who}-key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    from collections import Counter
    print(Counter(i["stratum"] for i in items))


def merge(memory, who, run="sample"):
    key = json.loads((keeper(memory, run) / f"{who}-key.json").read_text(encoding="utf-8"))
    got, seen, folder = {}, set(), blind_dir(who, run)
    for n in range(1, RUNS[run][0] + 1):
        out = json.loads((folder / f"out/batch-{n}.json").read_text(encoding="utf-8"))
        want = {x["id"] for x in json.loads((folder / f"in/batch-{n}.json").read_text(encoding="utf-8"))}
        assert set(out) == want, f"batch-{n}: ids differ from its input"
        seen |= want
        for bid, v in out.items():
            parsed = pilot.parse(json.dumps(v))
            assert parsed, f"batch-{n} {bid}: not a verdict"
            got[key[bid]] = dict(verdict=parsed[0], confidence=parsed[1], batch=n)
    assert seen == set(key)
    (keeper(memory, run) / f"answers-{who}.json").write_text(json.dumps(got, indent=1), encoding="utf-8")
    print("merged", len(got))


def kept(writer, checker):
    return checker != "NO" if writer == "YES" else checker == "NO"


def report(memory, run="sample"):
    folder = keeper(memory, run)
    items = json.loads((folder / "items.json").read_text(encoding="utf-8"))
    answers = {w: json.loads((folder / f"answers-{w}.json").read_text(encoding="utf-8")) for w in WHO}
    out = dict(standard="labeling-standard-20261214 + addendum-20261218", rule="writer YES kept unless NO; NO kept only on NO",
               checkers={}, strata={}, both={})
    for w, ans in answers.items():
        misses = {}
        for it in items:
            if it["src"] == "exam" and ans[it["item"]]["verdict"] != it["writer"]:
                misses[ans[it["item"]]["batch"]] = misses.get(ans[it["item"]]["batch"], 0) + 1
        out["checkers"][w] = dict(exam_right=sum(i["src"] == "exam" for i in items) - sum(misses.values()), exam_misses_by_batch=misses,
                                  batches_to_redo=sorted(b for b, m in misses.items() if m >= 2))
    audit = [it for it in items if it["src"] != "exam"]
    for it in audit:
        s = out["strata"].setdefault(it["stratum"], dict(n=0, **{f"kept_{w}": 0 for w in WHO}, kept_both=0))
        k = {w: kept(it["writer"], answers[w][it["item"]]["verdict"]) for w in WHO}
        s["n"] += 1
        s["kept_both"] += all(k.values())
        for w in WHO:
            s[f"kept_{w}"] += k[w]
    agree = lambda f: sum(f(it) for it in audit)
    out["both"] = dict(n=len(audit), kept_both=agree(lambda i: all(kept(i["writer"], answers[w][i["item"]]["verdict"]) for w in WHO)),
                       dropped_both=agree(lambda i: not any(kept(i["writer"], answers[w][i["item"]]["verdict"]) for w in WHO)),
                       same_verdict=agree(lambda i: answers["gpt"][i["item"]]["verdict"] == answers["qwen"][i["item"]]["verdict"]))
    (HERE / ("summary.json" if run == "sample" else f"summary-{run}.json")).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))
    sheet(folder, audit, answers)


def sheet(folder, audit, answers):
    """Up to 30 pairs dropped by either checker, plus 20 kept by both, shuffled, for the user to judge."""
    dropped = [i for i in audit if not all(kept(i["writer"], answers[w][i["item"]]["verdict"]) for w in WHO)]
    rest = [i for i in audit if i not in dropped]
    show = random.Random(6).sample(dropped, min(30, len(dropped))) + random.Random(7).sample(rest, min(20, len(rest)))
    random.Random(8).shuffle(show)
    lines = ["# 旧标签体检核查单", "", "每对请判：这条记忆对这句话该不该给（按原标准 + 12-18 补充）。只写 YES / NO / ?。", ""]
    for n, it in enumerate(show, 1):
        lines += [f"## {n}. `{it['item']}`", "", f"**用户原话**：{it['q']}", "", f"**候选记忆**：{it['fact']}", "",
                  "判定：", ""]
    (folder / "review-sheet.md").write_text("\n".join(lines), encoding="utf-8")
    print("sheet", len(show), "dropped", len(dropped))


def selftest():
    assert kept("YES", "UNCERTAIN") and kept("YES", "YES") and not kept("YES", "NO")
    assert kept("NO", "NO") and not kept("NO", "UNCERTAIN") and not kept("NO", "YES")
    rng = random.Random(0)
    b = layout([dict(n=i) for i in range(300)], [dict(e=i) for i in range(30)], rng, 6)
    assert [len(x) for x in b] == [55] * 6 and all(sum("e" in i for i in x) == 5 for x in b)
    assert "条件未知" in SYSTEM and SYSTEM.endswith(pilot.SYSTEM[len(pilot.STANDARD):])
    print("selftest ok")


if __name__ == "__main__":
    dict(selftest=selftest, build=build, merge=merge, report=report)[sys.argv[1]](*sys.argv[2:])
