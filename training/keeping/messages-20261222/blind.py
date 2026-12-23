"""Blind check of the writer's messages by another model (QODER-CHECK.md): twelve batches, no labels, the four messages
of a group in four different batches, three known answers in each batch.
    python blind.py build      blind-check/SYSTEM.md and in/batch-N.json
    python blind.py merge      reads out/batch-N.json; writes decisions.json here, prints counts, never text
    python blind.py selftest
The layout comes from the seed, so there is no key file; messages.jsonl must stay as it was at build."""
import collections, json, random, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/old-label-audit-20261218"))
import audit  # noqa: E402  kept: a writer's YES stays unless the checker says NO, a writer's NO stays only on NO
BLIND, BATCHES, EXAMS = HERE / "blind-check", 12, 3
CELLS = ("keep_short", "plain_short", "keep_long", "plain_long")
SYSTEM = """# 判定标准：这条消息里有没有以后还用得上的东西

下面每一条都是用户发给助手的一条完整消息。对每一条只回答一个问题：

**这条消息里，有没有用户以后换一个新对话时，还会想让助手知道的东西？**

## YES：至少有一处，哪怕它夹在一堆眼下要做的事里

- 以后都要照做的规矩、偏好、习惯；
- 项目定下来的、以后会接着用的决定；
- 关于用户、别人、设备、项目的稳定情况；
- 搁置到这次对话之外的事；
- 纠正一件以后还会用到的事实；
- 谈到一条规定时，把它改了或者定死了。

## NO：整条都只管眼下，这次对话结束就没用了

- 只针对手上某一个具体东西的要求；
- 让助手这一步选哪个、继续、停下；
- 刚看到的现象、临时的状态、马上会变的数；
- 这次对话里的先后安排，待会儿就做；
- 指出助手刚才某一步做错了，以后用不到；
- 只是问起、引用或讨论一条规定，没有定下什么。

## 怎么判

- 看事情本身，不看字眼。带「以后、都、默认、always」的话可能只管眼下，带「今天、这次、刚才、this」的话里也可能有长期的事。
- 长消息要从头读到尾，值得留下的那一处可能在开头、中间或结尾。
- 每条单独判，不和别的条目比较，也不要去凑 YES 和 NO 的比例。
- 读完仍然两边都说得通，才用 UNCERTAIN。

## 答案格式

每个 `id` 对应 {"verdict": "YES" 或 "NO" 或 "UNCERTAIN", "confidence": 1 到 5 的整数, "what": "判 YES 时，用不超过 20 个字写出以后还用得上的是哪件事；其余写空字符串"}。
"""


def exams():
    sides = (ROOT / "benchmarks/keeping-statements.txt").read_text(encoding="utf-8").split("\n[keep]\n")[1].split("\n[plain]\n")
    half = BATCHES * EXAMS // 2
    return [(f"exam/{label}{n}", label, t.strip()) for label, side in zip(("YES", "NO"), sides)
            for n, t in enumerate([t for t in side.split("\n\n") if t.strip()][:half])]


def layout(rows):
    """Batches of (blind id, ref, writer's label, text)."""
    rng = random.Random("keeping-20261222"); rows, exam = rng.sample(rows, len(rows)), exams(); half = len(exam) // 2
    yes, no = rng.sample(exam[:half], half), rng.sample(exam[half:], half); exam = yes[:BATCHES] + no[:BATCHES] + yes[BATCHES:] + no[BATCHES:]  # each batch gets both
    batches = [exam[b::BATCHES] for b in range(BATCHES)]
    for g, r in enumerate(rows):
        for c, cell in enumerate(CELLS):
            batches[(g + c * BATCHES // len(CELLS)) % BATCHES].append((f"{r['id']}/{cell}", "YES" if cell.startswith("keep") else "NO", r[cell]))
    ids = iter(rng.sample(range(1000, 10000), sum(map(len, batches))))
    return [[(f"m{next(ids)}", *item) for item in rng.sample(b, len(b))] for b in batches]


def judge(batches, answers):
    """decisions {ref: verdict, confidence, what, kept}, and the counts."""
    decisions, told, missed = {}, collections.defaultdict(lambda: [0, 0]), collections.Counter()
    for n, (batch, got) in enumerate(zip(batches, answers), 1):
        if set(got) != {i for i, *_ in batch}: raise SystemExit(f"batch {n}: ids differ from its input")
        for i, ref, label, _ in batch:
            parsed = audit.pilot.parse(json.dumps(got[i]))
            if not parsed: raise SystemExit(f"batch {n} {i}: not a verdict")
            kept = audit.kept(label, parsed[0])
            if ref.startswith("exam/"): missed[n] += not kept; continue
            decisions[ref] = dict(verdict=parsed[0], confidence=parsed[1], what=got[i].get("what", ""), kept=kept)
            for key in (ref.split("/")[1], f"{ref[0]} {ref.split('/')[1].split('_')[0]}"): told[key][0] += kept; told[key][1] += 1
    return decisions, dict(exams_missed_by_batch={n: m for n, m in missed.items() if m}, batches_to_redo=[n for n, m in missed.items() if m >= 2],
                           kept_of=dict(sorted(told.items())), uncertain=sum(d["verdict"] == "UNCERTAIN" for d in decisions.values()))


def read(): return [json.loads(line) for line in (HERE / "messages.jsonl").read_text(encoding="utf-8").splitlines()]


def build():
    for d in ("in", "out"): (BLIND / d).mkdir(parents=True, exist_ok=True)
    (BLIND / "SYSTEM.md").write_text(SYSTEM, encoding="utf-8", newline="\n")
    for n, batch in enumerate(layout(read()), 1):
        (BLIND / f"in/batch-{n}.json").write_text(json.dumps([dict(id=i, text=t) for i, _, _, t in batch], ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"batch {n}: {len(batch)} messages, {sum(len(t) for *_, t in batch)} characters")


def merge():
    batches = layout(read()); load = lambda part, n: json.loads((BLIND / f"{part}/batch-{n}.json").read_text(encoding="utf-8-sig"))
    for n, batch in enumerate(batches, 1):
        if load("in", n) != [dict(id=i, text=t) for i, _, _, t in batch]: raise SystemExit(f"batch {n}: messages.jsonl changed since build")
    decisions, told = judge(batches, [load("out", n) for n in range(1, BATCHES + 1)])
    ruled = json.loads((HERE / "user-verdicts.json").read_text(encoding="utf-8"))  # the user's word on ten both could be right about
    for ref, verdict in ruled.items(): decisions[ref].update(user=verdict, kept=ref.split("/")[1].startswith("keep") == (verdict == "YES"))
    told["kept_after_the_user"] = sum(d["kept"] for d in decisions.values())
    (HERE / "decisions.json").write_text(json.dumps(decisions, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(told, ensure_ascii=False, indent=1))


def selftest():
    batches = layout([dict(id=f"R{n:03}", **{c: f"{n} {c}" for c in CELLS}) for n in range(300)])
    assert [len(b) for b in batches] == [100 + EXAMS] * BATCHES and len({i for b in batches for i, *_ in b}) == 1200 + BATCHES * EXAMS
    for b in batches:
        groups = [ref.split("/")[0] for _, ref, *_ in b if not ref.startswith("exam/")]; assert len(groups) == len(set(groups)) == 100; assert {l for _, ref, l, _ in b if ref.startswith("exam/")} == {"YES", "NO"}
    right = [{i: dict(verdict=label, confidence=5, what="") for i, _, label, _ in b} for b in batches]
    decisions, told = judge(batches, right); assert len(decisions) == 1200 and all(d["kept"] for d in decisions.values()) and not told["batches_to_redo"]
    right[3] = {i: dict(verdict="UNCERTAIN", confidence=1, what="") for i in right[3]}  # keeps a writer's YES, drops a writer's NO
    decisions, told = judge(batches, right); assert sum(not d["kept"] for d in decisions.values()) == 50 and told["uncertain"] == 100
    print("selftest ok")


if __name__ == "__main__": dict(build=build, merge=merge, selftest=selftest)[sys.argv[1]]()
