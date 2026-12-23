"""Cross-check of the writers' drafts: GPT judges Qwen's pairs and Qwen judges GPT's, blind, with the rule from the
labeler pilot (writer YES kept unless the checker says NO; writer NO kept only on NO). Each batch carries pilot exams.

    python crosscheck.py build  <memory dir> [run]    # run: pilot (default) | r2 (Qwen checks gpt-2) | r3, r4 (DeepSeek checks gpt-3, gpt-4); blind-check-<checker>/ here; key in <memory dir>/label-audit/new/
    python crosscheck.py merge  <memory dir> <checker>
    python crosscheck.py report <memory dir>          # crosscheck-summary.json here; review sheet in the keeper's dir
    python crosscheck.py spot   <memory dir>          # blind-spot/: 20 pairs both rules kept (5 probe + 15), for Fable to measure
    python crosscheck.py selftest

Run from the repository root with PYTHONPATH=src;benchmarks. Pair kinds give (yes, fact) YES and (no, fact) NO;
twohop gives (yes, bridge) YES, then the engine's two-hop query with bridge recalled: fact YES, other NO."""
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "results/old-label-audit-20261218"), str(ROOT / "src")]
import audit  # noqa: E402  exams, layout, kept, text, SYSTEM
from agents_memory_ledger.engine.semantic.judged_recall import two_hop_query  # noqa: E402

ROUNDS = {"pilot": ({"gpt": "qwen", "qwen": "gpt"}, 4, 2),  # run: ({checker: writer file}, batches, exam stride)
          "r2": ({"qwen": "gpt-2"}, 10, 1),
          # the long-fact batches (WRITER-LONG.md). Since 2026-12-20 the reviewer of training data is DeepSeek
          "r3": ({"deepseek": "gpt-3"}, 3, 1), "r4": ({"deepseek": "gpt-4"}, 10, 1)}
CHECKS = ROUNDS["pilot"][0]  # spot() samples the pilot round


def tag(run, checker):
    return checker if run == "pilot" else f"{run}-{checker}"  # pilot files keep their first names
SYSTEM = audit.SYSTEM.replace("下面给你一句用户原话和一条候选记忆", "下面给你一句用户原话和一条候选记忆（原话后面若有 "
                              "[Already recalled]，下面列的是已经交给 agent 的记忆，只判断这条候选是否还需要给）")


def pairs(writer):
    out = []
    for line in (HERE / f"{writer}.jsonl").read_text(encoding="utf-8-sig").splitlines():
        r = json.loads(line)
        if r["kind"] == "twohop":
            hop = two_hop_query(r["yes"], [dict(content=r["bridge"])])
            got = [("bridge", r["yes"], r["bridge"], "YES"), ("fact", hop, r["fact"], "YES"), ("other", hop, r["other"], "NO")]
        else:
            got = [("yes", r["yes"], r["fact"], "YES"), ("no", r["no"], r["fact"], "NO")]
        out += [dict(src=writer, ref=f"{r['id']}/{side}", q=q, fact=f, writer=label, stratum=f"{r['kind']}/{side}")
                for side, q, f, label in got]
    return out


def keeper(memory):
    out = Path(memory) / "label-audit/new"
    out.mkdir(parents=True, exist_ok=True)
    return out


def build(memory, run="pilot"):
    checks, batches, stride = ROUNDS[run]
    rng = random.Random(20261218)
    exams = audit.exams(memory, rng)[::stride]
    for checker, writer in checks.items():
        items = pairs(writer) + [dict(e) for e in exams]
        for n, it in enumerate(items, 1):
            it["item"] = f"{tag(run, checker)}-{n:03d}"
        r = random.Random(f"{tag(run, checker)}-check")
        ids, key, out = r.sample(range(1000, 10000), len(items)), {}, HERE / f"blind-check-{tag(run, checker)}"
        (out / "in").mkdir(parents=True, exist_ok=True)
        (out / "out").mkdir(exist_ok=True)
        (out / "SYSTEM.md").write_text(SYSTEM, encoding="utf-8")
        for n, batch in enumerate(audit.layout([i for i in items if i["src"] != "exam"],
                                               [i for i in items if i["src"] == "exam"], r, batches), 1):
            rows = []
            for it in batch:
                bid = f"x{ids.pop()}"
                key[bid] = it["item"]
                rows.append(dict(id=bid, text=audit.text(it["q"], it["fact"])))
            (out / f"in/batch-{n}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        (keeper(memory) / f"{tag(run, checker)}-items.json").write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
        (keeper(memory) / f"{tag(run, checker)}-key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
        print(checker, "checks", writer, len(items), "items")


def merge(memory, checker, run="pilot"):
    name = tag(run, checker)
    key = json.loads((keeper(memory) / f"{name}-key.json").read_text(encoding="utf-8"))
    got, seen, folder = {}, set(), HERE / f"blind-check-{name}"
    for n in range(1, ROUNDS[run][1] + 1):
        out = json.loads((folder / f"out/batch-{n}.json").read_text(encoding="utf-8"))
        want = {x["id"] for x in json.loads((folder / f"in/batch-{n}.json").read_text(encoding="utf-8"))}
        assert set(out) == want, f"batch-{n}: ids differ from its input"
        seen |= want
        for bid, v in out.items():
            parsed = audit.pilot.parse(json.dumps(v))
            assert parsed, f"batch-{n} {bid}: not a verdict"
            got[key[bid]] = dict(verdict=parsed[0], confidence=parsed[1], batch=n)
    assert seen == set(key)
    (keeper(memory) / f"{name}-answers.json").write_text(json.dumps(got, indent=1), encoding="utf-8")
    print("merged", len(got))


def report(memory, run="pilot"):
    out, sheet = {}, []
    for checker, writer in ROUNDS[run][0].items():
        items = json.loads((keeper(memory) / f"{tag(run, checker)}-items.json").read_text(encoding="utf-8"))
        ans = json.loads((keeper(memory) / f"{tag(run, checker)}-answers.json").read_text(encoding="utf-8"))
        misses = {}
        for it in items:
            # a miss is what the rule would get wrong: UNCERTAIN on a YES exam still keeps it
            if it["src"] == "exam" and not audit.kept(it["writer"], ans[it["item"]]["verdict"]):
                misses[ans[it["item"]]["batch"]] = misses.get(ans[it["item"]]["batch"], 0) + 1
        strata = {}
        for it in items:
            if it["src"] == "exam":
                continue
            s = strata.setdefault(it["stratum"], dict(n=0, kept=0))
            k = audit.kept(it["writer"], ans[it["item"]]["verdict"])
            s["n"] += 1
            s["kept"] += k
            if not k:
                sheet.append(it)
        out[f"{checker} checks {writer}"] = dict(exam_right=sum(i["src"] == "exam" for i in items) - sum(misses.values()),
                                                 exam_misses_by_batch=misses,
                                                 batches_to_redo=sorted(b for b, m in misses.items() if m >= 2),
                                                 kept=sum(s["kept"] for s in strata.values()),
                                                 n=sum(s["n"] for s in strata.values()), strata=strata)
    (HERE / ("crosscheck-summary.json" if run == "pilot" else f"crosscheck-{run}-summary.json")).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    random.Random(9).shuffle(sheet)
    lines = ["# 新数据互核核查单", "", "每对请判：这条记忆对这句话该不该给（按原标准 + 12-18 补充）。写 YES / NO / ?。", ""]
    for n, it in enumerate(sheet, 1):
        lines += [f"## {n}. `{it['item']}`", "", "**用户原话**：", "", "```", it["q"], "```", "",
                  f"**候选记忆**：{it['fact']}", "", "判定：", ""]
    (keeper(memory) / ("review-sheet.md" if run == "pilot" else f"review-sheet-{run}.md")).write_text("\n".join(lines), encoding="utf-8")
    print("sheet", len(sheet))


def spot(memory):
    """Fable measures, never labels: 20 kept pairs (10 per writer), probe.json first to price the run."""
    rng, picked = random.Random("spot1218"), []
    for checker in CHECKS:
        items = json.loads((keeper(memory) / f"{checker}-items.json").read_text(encoding="utf-8"))
        ans = json.loads((keeper(memory) / f"{checker}-answers.json").read_text(encoding="utf-8"))
        picked += rng.sample([i for i in items if i["src"] != "exam"
                              and audit.kept(i["writer"], ans[i["item"]]["verdict"])], 10)
    rng.shuffle(picked)
    out, key = HERE / "blind-spot", {}
    (out / "in").mkdir(parents=True, exist_ok=True)
    (out / "out").mkdir(exist_ok=True)
    (out / "SYSTEM.md").write_text(SYSTEM, encoding="utf-8")
    for name, part in (("probe", picked[:5]), ("rest", picked[5:])):
        rows = []
        for n, it in enumerate(part):
            bid = f"s{rng.randrange(100, 1000)}{n}"
            key[bid] = it["item"]
            rows.append(dict(id=bid, text=audit.text(it["q"], it["fact"])))
        (out / f"in/{name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    (keeper(memory) / "spot-key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    print("spot", len(key))


def selftest():
    q = two_hop_query("组长请假谁顶", [dict(content="组长是程砚。")])
    assert q == "组长请假谁顶\n[Already recalled]\n- 组长是程砚。", q
    assert "[Already recalled]" in SYSTEM and SYSTEM != audit.SYSTEM
    print("selftest ok")


if __name__ == "__main__":
    dict(selftest=selftest, build=build, merge=merge, report=report, spot=spot)[sys.argv[1]](*sys.argv[2:])
