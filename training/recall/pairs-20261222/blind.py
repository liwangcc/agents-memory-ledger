"""DeepSeek 1214 judges the six new cells of each group, blind (WRITER.md; the two old cells were judged on 2026-12-21).
    python blind.py ask <memory dir> [requests]   judges what blind.jsonl does not hold yet, from every batch that is whole
    python blind.py report <memory dir>           counts by cell, and the known answers it got right
From the repository root with PYTHONPATH=src;benchmarks. Twenty pairs a request, never two of one group, one known answer in each.
Prints ids and counts, never text, an endpoint or a key."""
import json, random, sys, threading
from concurrent.futures import ThreadPoolExecutor
import check
sys.path.insert(0, str(check.HERE.parents[2] / "results/old-label-audit-20261218"))
import audit, requests, shared_reader as sr
LOG = check.HERE / "blind.jsonl"; EACH = 20; MOST_TOKENS = 6_000_000  # of input and output together, over all runs
CELLS = {("ask1", 1): "YES", ("ask2", 1): "NO", ("q1", 2): "NO", ("ask1", 2): "NO", ("q2", 2): "YES", ("ask2", 2): "YES"}
SYSTEM = audit.pilot.STANDARD + "\n\n---\n\n" + audit.ADDENDUM + """

---
你是标注者。下面给你一个 JSON 列表，每一项有 id 和 text，text 里是一句用户原话和一条候选记忆。按上面的标准，判断这条记忆对这次回复或执行是否有用。
每一项单独判，不参考别的项。只输出一个 JSON 对象，不写理由，把每个 id 对应到 {"verdict": "YES" 或 "NO" 或 "UNCERTAIN", "confidence": 1 到 5 的整数}。
confidence 是你对这个判断的把握，5 最有把握。"""
EXTRA = dict(audit.pilot.HIGH, max_tokens=32000)
class Patient(requests.Session):  # twenty pairs with reasoning outlast the reader's 70 seconds
    def post(self, *a, **k): return super().post(*a, **dict(k, timeout=(10, 900)))
def items():
    for n in range(1, check.BATCHES + 1):
        path = check.HERE / f"out/batch-{n:02}.jsonl"; given = check.read(check.HERE / f"in/batch-{n:02}.jsonl")
        got = check.read(path) if path.exists() else []
        if check.faults(given, got): continue
        for g, r in zip(given, got):
            if "skip" not in r:
                r = dict(g, **r)
                yield from (dict(ref=f"{r['id']}/{q}/fact{f}", group=r["id"], cell=f"{q}/fact{f}", kind=r["kind"], writer=y, q=r[q], fact=r[f"fact{f}"]) for (q, f), y in CELLS.items())
def log(): return check.read(LOG) if LOG.exists() else []
def judged(): return {ref: v for r in log() for ref, v in r["got"].items()}
def packs(todo, exams, start):
    """Each new pair goes to the first open request without its group; the last ones may be short."""
    random.Random(start).shuffle(todo); full, open_ = [], []
    for it in todo:
        at = next((p for p in open_ if it["group"] not in {x["group"] for x in p}), None)
        if at is None: at = []; open_.append(at)
        at.append(it)
        if len(at) == EACH - 1: open_.remove(at); full.append(at)
    for n, p in enumerate(full + open_): p.append(exams[(start + n) % len(exams)]); random.Random(f"{start}/{n}").shuffle(p)
    return full + open_
def ask(memory, most="1000"):
    sr.SYSTEM, sr.MODEL = SYSTEM, audit.pilot.MODEL; old = log(); done = {ref for r in old for ref in r["got"]}; used = [sum(sum(r["usage"].values()) for r in old)]
    exams = [dict(e, group=f"exam-{n}") for n, e in enumerate(audit.exams(memory, random.Random(20261218)))]; random.Random(1).shuffle(exams)
    work = packs([i for i in items() if i["ref"] not in done], exams, len(old))[:int(most)]; lock, failed = threading.Lock(), []
    def one(pack):
        if used[0] > MOST_TOKENS: sr.shutdown.set(); failed.append("token limit"); return
        if not hasattr(sr.thread, "client"): sr.thread.client = Patient()
        try: got = sr.answer(json.dumps([dict(id=f"x{n}", text=audit.text(i["q"], i["fact"])) for n, i in enumerate(pack, 1)], ensure_ascii=False), extra=EXTRA)
        except RuntimeError as ex:
            with lock:
                failed.append(str(ex))
                if len(failed) >= 3 or str(ex).startswith(("401", "403", "429")): sr.shutdown.set()  # reported, not worked around
            return
        if got is None: return
        text = got["answer"]; at = text.find("{")
        try: said = json.loads(text[at:text.rindex("}") + 1])
        except ValueError: said = {}
        read = {i["ref"]: audit.pilot.parse(json.dumps(said.get(f"x{n}"))) for n, i in enumerate(pack, 1)} if isinstance(said, dict) else {}
        with lock:
            used[0] += sum(got["usage"].values())
            with LOG.open("a", encoding="utf-8", newline="\n") as f: f.write(json.dumps(dict(model=sr.MODEL, usage=got["usage"], finish=got["finish"], exams=[i["ref"] for i in pack if i.get("src") == "exam" and read.get(i["ref"])],
                right=[i["ref"] for i in pack if i.get("src") == "exam" and read.get(i["ref"]) and read[i["ref"]][0] == i["writer"]], got={k: v for k, v in read.items() if v and not k.startswith("p")}, unread=sum(not v for v in read.values()))) + "\n")
    with ThreadPoolExecutor(32) as pool: list(pool.map(one, work))
    new = log()[len(old):]; print(dict(asked=len(work), answered=len(new), failed=sorted(set(failed)), pairs=sum(len(r["got"]) for r in new), unread=sum(r["unread"] for r in new), cut_off=sum(r["finish"] == "length" for r in new),
        tokens_in=sum(r["usage"]["prompt_tokens"] for r in new), tokens_out=sum(r["usage"]["completion_tokens"] for r in new), left=sum(i["ref"] not in judged() for i in items())))
def report(memory):
    rows, said = log(), judged(); out = {}
    for i in items():
        if i["ref"] in said:
            c = out.setdefault(i["cell"], dict(writer=i["writer"], n=0, YES=0, NO=0, UNCERTAIN=0, kept=0)); v = said[i["ref"]][0]; c["n"] += 1; c[v] += 1; c["kept"] += audit.kept(i["writer"], v)
    print(json.dumps(dict(exams=sum(len(r["exams"]) for r in rows), right=sum(len(r["right"]) for r in rows), cells=out), indent=1))
if __name__ == "__main__": dict(ask=ask, report=report)[sys.argv[1]](*sys.argv[2:])
