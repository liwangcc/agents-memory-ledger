"""Offline scoring from the saved raw scores. The only script that reads gold, question types and peer results.

No model and no GPU. `pilot` checks the 20-question trial. Without arguments it rebuilds summary.json, the
anonymous per-question files and tables.md.
"""
import argparse
import json
import math
from statistics import median

import numpy as np

from common import EXTRA, FIXTURES, GROUPS, OUT, PLAN, ROOT, SUITES, TOP, load, qid, require, save, sha

PAIRS = (("i2b-lora", "i2b-base"), ("i2b-lora", "hs"), ("i2b-lora", "q06-lora"), ("q06-lora", "hs"),
         ("i2b-base", "hs"), ("q06-lora", "i2b-base"), ("hs-date", "hs"))
SEED, RESAMPLES = 20261219, 10000
EXPECTED = {"locomo": dict(questions=1986, pairs=16967, labelled=1527, hit=1220, full=1003),
            "lme": dict(questions=102, pairs=1020, labelled=72, hit=71, full=66, latest=67)}
ARCHIVED = {"q06-lora": "standard", "i2b-lora": "instinct-2b-bf16"}


def unit(suite, cid):
    """A LongMemEval slice S#T#P# is evidence for its turn S#T#."""
    return cid.split("P", 1)[0] if suite == "lme" else cid


def order(ids, scores):
    """Raw score descending, ties by candidate ID."""
    return [i for _, i in sorted(zip(scores, ids), key=lambda p: (-p[0], p[1]))]


def judge(suite, gold, shown):
    units = [unit(suite, c) for c in shown[:TOP]]
    found = len(set(units) & gold["targets"])
    first = next((n for n, u in enumerate(units, 1) if u in gold["targets"]), 0)
    return dict(hit1=int(first == 1), hit5=int(first > 0), rr=1 / first if first else 0.0, first=first,
                full=int(found == len(gold["targets"])), found=found, extra=len(units) - found,
                latest=int(bool(gold["latest"]) and gold["latest"] in units))


def reach(suite, gold, pool):
    units = {unit(suite, c) for c in pool}
    return dict(pool=len(pool), targets=len(gold["targets"]), inside=len(gold["targets"] & units),
                full=int(gold["targets"] <= units and len(gold["targets"]) <= TOP),
                latest=int(bool(gold["latest"]) and gold["latest"] in units), units=units)


def total(items):
    out = {k: sum(x[k] for x in items) for k in ("hit1", "hit5", "full", "found", "extra", "latest")}
    return dict(out, n=len(items), mrr=sum(x["rr"] for x in items) / len(items) if items else 0.0)


def mcnemar(gained, lost):
    n = gained + lost
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(gained, lost) + 1)) / 2 ** n) if n else 1.0


def interval(diffs):
    """Mean paired difference with a 95% percentile bootstrap interval over questions."""
    d = np.asarray(diffs, float)
    if not len(d):
        return [0.0, 0.0, 0.0]
    means = d[np.random.default_rng(SEED).integers(0, len(d), (RESAMPLES, len(d)))].mean(1)
    return [float(d.mean()), *map(float, np.percentile(means, [2.5, 97.5]))]


def paired(a, b, ids, bootstrap=True):
    out = {}
    for k in ("hit1", "hit5", "full"):
        gained, lost = sum(a[q][k] > b[q][k] for q in ids), sum(a[q][k] < b[q][k] for q in ids)
        out[k] = dict(gained=gained, lost=lost, p=mcnemar(gained, lost))
    if bootstrap:
        out["hit5"]["diff"] = interval([a[q]["hit5"] - b[q]["hit5"] for q in ids])
        out["mrr"] = interval([a[q]["rr"] - b[q]["rr"] for q in ids])
    return out


def auroc(positive, negative):
    wins = sum(p > n for p in positive for n in negative)
    ties = sum(p == n for p in positive for n in negative)
    pairs = len(positive) * len(negative)
    return dict(auroc=(wins + ties / 2) / pairs if pairs else None, wins=wins, ties=ties, pairs=pairs,
                positives=len(positive), negatives=len(negative))


def tie_bounds(suite, gold, pool, scored, ids):
    """How far Hit@1 and Hit@5 could move if every tie fell against, or for, the evidence. BF16 scores tie often."""
    out = dict(top_tied=0, hit1=[0, 0], hit5=[0, 0])
    for q in ids:
        target = [unit(suite, c) in gold[q]["targets"] for c in pool[q]]
        out["top_tied"] += scored[q].count(max(scored[q])) > 1
        for side, lucky in enumerate((False, True)):
            ranked = sorted(zip(scored[q], target), key=lambda p: (-p[0], p[1] != lucky))
            out["hit1"][side] += ranked[0][1]
            out["hit5"][side] += any(t for _, t in ranked[:TOP])
    return out


def golds():
    require(sha(FIXTURES) == load(PLAN)["inputs"]["fixtures_file_sha256"], "fixture file changed")
    out = {}
    for suite in SUITES:
        out[suite] = {}
        for r in load(FIXTURES)[suite]:
            empty = bool(r.get("abstain"))
            out[suite][qid(suite, r["key"])] = dict(
                key=r["key"], targets=set(r["targets"]), latest=None if empty else r.get("latest"), abstain=empty,
                category=r.get("category"), conv=r["key"].split("/")[0] if suite == "locomo" else None,
                peers=r["peers"])
    return out


def scores(stage, group):
    path = OUT / "scores" / stage / f"{group}.json"
    return load(path) if path.exists() else None


def speed(raw, suite):
    ms = np.array(list(raw["seconds"][suite].values())) * 1000
    pairs = sum(len(v) for v in raw["scores"][suite].values())
    return dict(questions=len(ms), pairs=pairs, p50_ms=float(np.percentile(ms, 50)),
                p95_ms=float(np.percentile(ms, 95)), pairs_per_second=pairs / (ms.sum() / 1000),
                peak_allocated_mib=raw["device"]["peak_allocated_mib"],
                peak_reserved_mib=raw["device"]["peak_reserved_mib"], dtype=raw["model"]["dtype"],
                tokens=raw["tokens"][suite], status=raw["status"])


def evaluate(stage, gold):
    """Everything about one stage: {suite: results}, the judged rows and the anonymous per-question lines."""
    pools = load(OUT / f"pools/{stage}.json")
    pools = pools.get("pools", pools)
    raws = {g: r for g in GROUPS + EXTRA if (r := scores(stage, g))}
    result, judged, lines = {}, {}, []
    for suite in SUITES:
        g, pool = gold[suite], pools[suite]
        require(set(pool) == set(g), "pool and gold cover different questions")
        reached = {q: reach(suite, g[q], pool[q]) for q in g}
        labelled = sorted(q for q in g if g[q]["targets"])
        subsets = dict(all=labelled, in_pool=[q for q in labelled if reached[q]["inside"]],
                       over_five=[q for q in labelled if reached[q]["pool"] > TOP])
        bounds = dict(questions=len(g), pairs=sum(len(p) for p in pool.values()), labelled=len(labelled),
                      hit=len(subsets["in_pool"]), full=sum(reached[q]["full"] for q in labelled),
                      targets=sum(reached[q]["targets"] for q in labelled),
                      targets_inside=sum(reached[q]["inside"] for q in labelled))
        if suite == "lme":
            bounds["latest"] = sum(reached[q]["latest"] for q in labelled)
        if stage == "fixed":
            require(all(bounds[k] == v for k, v in EXPECTED[suite].items()), f"pool self-check failed: {bounds}")
        judged[suite], tops, ties = {}, {}, {}
        for group, raw in raws.items():
            s = raw["scores"].get(suite, {})
            require(set(s) <= set(pool) and all(len(s[q]) == len(pool[q]) for q in s), "scores do not fit the pool")
            if set(s) != set(pool):  # a partial run is reported by its status, never mixed into the comparison
                continue
            judged[suite][group] = {q: judge(suite, g[q], order(pool[q], s[q])) for q in labelled}
            tops[group] = {q: max(s[q]) for q in s}
            ties[group] = tie_bounds(suite, g, pool, s, labelled)
        done = judged[suite]
        out = dict(bounds=bounds, speed={k: speed(raws[k], suite) for k in done}, ties=ties,
                   metrics={k: {name: total([v[q] for q in ids]) for name, ids in subsets.items()}
                            for k, v in done.items()},
                   paired={f"{a} vs {b}": {name: paired(done[a], done[b], ids) for name, ids in subsets.items()}
                           for a, b in PAIRS if a in done and b in done})
        if suite == "locomo":
            convs = sorted({g[q]["conv"] for q in labelled}, key=int)
            by_conv = {c: [q for q in labelled if g[q]["conv"] == c] for c in convs}
            out["conversations"] = {c: dict(n=len(ids), **{k: total([v[q] for q in ids]) for k, v in done.items()})
                                    for c, ids in by_conv.items()}
            out["conversation_wins"] = {}
            for a, b in PAIRS:
                if a in done and b in done:
                    net = [(p := paired(done[a], done[b], ids, False)["hit5"])["gained"] - p["lost"]
                           for ids in by_conv.values()]
                    out["conversation_wins"][f"{a} vs {b}"] = dict(
                        won=sum(x > 0 for x in net), lost=sum(x < 0 for x in net), tied=sum(x == 0 for x in net))
            cats = sorted({g[q]["category"] for q in labelled})
            out["categories"] = {str(c): {k: total([v[q] for q in labelled if g[q]["category"] == c])
                                          for k, v in done.items()} for c in cats}
            blank = [q for q in g if not g[q]["targets"]]
            miss = [q for q in labelled if not reached[q]["inside"]]
            out["top_score"] = {k: dict(
                unlabelled=len(blank), median_unlabelled=median(t[q] for q in blank),
                median_in_pool=median(t[q] for q in subsets["in_pool"]), median_not_in_pool=median(t[q] for q in miss),
                in_pool_vs_not=auroc([t[q] for q in subsets["in_pool"]], [t[q] for q in miss]))
                for k, t in tops.items()}
        else:
            empty = [q for q in g if g[q]["abstain"]]
            out["abstention"] = {k: auroc([t[q] for q in labelled], [t[q] for q in empty]) for k, t in tops.items()}
        if stage == "fixed":  # archived end-to-end systems on the same questions. Not a reranker comparison.
            out["peers"] = {mode: total([judge(suite, g[q], g[q]["peers"][mode]) for q in labelled])
                            for mode in sorted(next(iter(g.values()))["peers"])}
        result[suite] = out
        for q in sorted(g):
            lines.append(dict(suite=suite, qid=q, conv=g[q]["conv"], category=g[q]["category"],
                              labelled=bool(g[q]["targets"]), abstain=g[q]["abstain"], pool=reached[q]["pool"],
                              targets=reached[q]["targets"], targets_in_pool=reached[q]["inside"],
                              groups={k: dict(top_score=round(tops[k][q], 4),
                                              **({x: v[q][x] for x in ("first", "found", "full", "latest")}
                                                 if q in v else {})) for k, v in done.items()}))
    return result, judged, lines


def widening(gold, fixed, wide):
    """What the wider pool adds, and what the extra distractors cost on questions the old pool already covered."""
    old, new = load(OUT / "pools/fixed.json"), load(OUT / "pools/wide.json")
    out = {}
    for suite in SUITES:
        g = gold[suite]
        labelled = sorted(q for q in g if g[q]["targets"])
        a = {q: reach(suite, g[q], old[suite][q]) for q in labelled}
        b = {q: reach(suite, g[q], new["pools"][suite][q]) for q in labelled}
        covered = [q for q in labelled if a[q]["inside"]]
        fresh = [q for q in labelled if b[q]["inside"] and not a[q]["inside"]]
        out[suite] = dict(
            pool=new["stats"][suite],
            old_pool_kept=sum(set(old[suite][q]) <= set(new["pools"][suite][q]) for q in g),
            targets_entered=sum(len(g[q]["targets"] & (b[q]["units"] - a[q]["units"])) for q in labelled),
            targets_left=sum(len(g[q]["targets"] & (a[q]["units"] - b[q]["units"])) for q in labelled),
            questions_newly_covered=len(fresh), questions_no_longer_covered=sum(not b[q]["inside"] for q in covered),
            groups={k: dict(all=paired(v, fixed[suite][k], labelled),
                            previously_covered=paired(v, fixed[suite][k], covered),
                            newly_covered_hit5=sum(v[q]["hit5"] for q in fresh))
                    for k, v in wide[suite].items() if k in fixed[suite]})
    return out


def pilot(gold):
    """The checks plan.json promised before the full run."""
    pools = load(OUT / "pools/fixed.json")
    raws = {g: scores("pilot", g) for g in GROUPS + EXTRA}
    require(all(raws.values()), "missing pilot scores")
    report, ok = {}, True
    for group, raw in raws.items():
        gaps = dict(repeat=0.0, archived=0.0, adapter=[])
        wins = pairs = same = questions = 0
        for suite in SUITES:
            g, s = gold[suite], raw["scores"][suite]
            require(len(s) == 20 and all(len(v) == len(pools[suite][q]) for q, v in s.items()), "mapping failure")
            old = (load(ROOT / "results/recall-candidates-20261218/evaluation" / ARCHIVED[group] / f"{suite}.json")
                   ["logits"] if group in ARCHIVED else None)
            for q, values in s.items():
                again = raw["repeat"][suite][q]
                gaps["repeat"] = max(gaps["repeat"], *(abs(x - y) for x, y in zip(values, again)))
                same += order(pools[suite][q], values)[:TOP] == order(pools[suite][q], again)[:TOP]
                questions += 1
                if old:
                    gaps["archived"] = max(gaps["archived"], *(abs(x - y) for x, y in zip(values, old[g[q]["key"]])))
                other = (raw.get("adapter_off", {}).get(suite, {}).get(q)
                         or (raws["i2b-base"]["scores"][suite][q] if group == "i2b-lora" else None))
                if other:
                    gaps["adapter"] += [abs(x - y) for x, y in zip(values, other)]
                hit = [unit(suite, c) in g[q]["targets"] for c in pools[suite][q]]
                yes, no = [v for v, h in zip(values, hit) if h], [v for v, h in zip(values, hit) if not h]
                wins += sum((x > y) + (x == y) / 2 for x in yes for y in no)
                pairs += len(yes) * len(no)
        adapter = sum(gaps["adapter"]) / len(gaps["adapter"]) if gaps["adapter"] else None
        truncated = sum(t["truncated"] for t in raw["tokens"].values())
        checks = dict(complete=raw["status"] == "complete", repeat=gaps["repeat"] <= 0.02, truncation=truncated == 0,
                      direction=wins / pairs > 0.5, archived=gaps["archived"] <= 0.25,
                      adapter=adapter is None or adapter > 0.1)
        report[group] = dict(checks=checks, repeat_max_abs=gaps["repeat"], same_top5=[same, questions],
                             archived_max_abs=gaps["archived"] if group in ARCHIVED else None,
                             adapter_mean_abs=adapter, gold_over_other_auc=wins / pairs, truncated=truncated,
                             tokens=raw["tokens"], device=raw["device"], model=raw["model"])
        ok &= all(checks.values())
        print(group, "PASS" if all(checks.values()) else "FAIL", {k: v for k, v in checks.items() if not v},
              "repeat", round(gaps["repeat"], 4), "archived", round(gaps["archived"], 4),
              "adapter", adapter and round(adapter, 3), "auc", round(wins / pairs, 3),
              "peak MiB", round(raw["device"]["peak_reserved_mib"]), flush=True)
    save(OUT / "pilot.json", dict(passed=ok, groups=report, plan_sha256=sha(PLAN)))
    require(ok, "pilot failed")
    print("PILOT PASSED")


def pct(k, n):
    return f"{k}/{n} ({100 * k / n:.1f}%)" if n else "0/0"


def table(head, body):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
                      *("| " + " | ".join(map(str, r)) + " |" for r in body)]) + "\n"


def tables(summary):
    """Markdown for the Chinese README. Every number comes from summary.json."""
    names = {"locomo": "LoCoMo", "lme": "LongMemEval"}
    subsets = {"all": "全体有标注题", "in_pool": "池内有目标", "over_five": "候选超过五条"}
    text = []
    for stage, title in (("fixed", "实验一 固定候选"), ("wide", "实验二 扩展池")):
        if stage not in summary:
            continue
        for suite in SUITES:
            r = summary[stage][suite]
            b = r["bounds"]
            text.append(f"## {title} · {names[suite]}\n")
            text.append(f"题数 {b['questions']}，配对 {b['pairs']}，有标注 {b['labelled']}，命中上限 "
                        f"{b['hit']}/{b['labelled']}，前五找全上限 {b['full']}/{b['labelled']}，目标在池内 "
                        f"{b['targets_inside']}/{b['targets']}"
                        + (f"，最新证据在池内 {b['latest']}/{b['labelled']}" if "latest" in b else "") + "。\n")
            head = ["模型", "范围", "题数", "Hit@1", "Hit@5", "MRR@5", "找全", "不同证据", "额外正文"]
            if suite == "lme":
                head.append("最新证据")
            body = []
            for k, per in r["metrics"].items():
                for name, m in per.items():
                    row = [k, subsets[name], m["n"], pct(m["hit1"], m["n"]), pct(m["hit5"], m["n"]),
                           f"{m['mrr']:.4f}", pct(m["full"], m["n"]), m["found"], m["extra"]]
                    body.append(row + [pct(m["latest"], m["n"])] if suite == "lme" else row)
            text.append(table(head, body))
            body = []
            for pair, per in r["paired"].items():
                for name in ("all", "over_five"):
                    p = per[name]
                    d, m = p["hit5"]["diff"], p["mrr"]
                    body.append([pair, subsets[name], *(f"+{p[k]['gained']} / -{p[k]['lost']} (p={p[k]['p']:.3g})"
                                                         for k in ("hit1", "hit5", "full")),
                                 f"{100 * d[0]:+.2f} [{100 * d[1]:+.2f}, {100 * d[2]:+.2f}]",
                                 f"{m[0]:+.4f} [{m[1]:+.4f}, {m[2]:+.4f}]"])
            text.append("并列的影响（全体有标注题；并列全判不利 至 全判有利）\n")
            text.append(table(["模型", "最高分并列的题", "Hit@1 范围", "Hit@5 范围"],
                              [[k, v["top_tied"], f"{v['hit1'][0]} 至 {v['hit1'][1]}", f"{v['hit5'][0]} 至 {v['hit5'][1]}"]
                               for k, v in r["ties"].items()]))
            text.append("逐题配对（前者相对后者：新增 / 丢失，McNemar 精确双侧；差值为配对自助 95% 区间）\n")
            text.append(table(["对比", "范围", "Hit@1", "Hit@5", "找全", "ΔHit@5 百分点", "ΔMRR@5"], body))
            if suite == "locomo":
                groups = list(r["metrics"])
                text.append("按对话库 Hit@5\n")
                text.append(table(["对话库", "题数", *groups],
                                  [[c, v["n"], *(v[k]["hit5"] for k in groups)]
                                   for c, v in r["conversations"].items()]))
                text.append(table(["对比", "胜", "负", "平"], [[k, v["won"], v["lost"], v["tied"]]
                                                             for k, v in r["conversation_wins"].items()]))
                text.append("按题型 Hit@5\n")
                text.append(table(["题型", "题数", *groups],
                                  [[c, next(iter(v.values()))["n"], *(v[k]["hit5"] for k in groups)]
                                   for c, v in r["categories"].items()]))
                text.append("每题最高分（459 道无标注题单列，不当空题）\n")
                text.append(table(["模型", "无标注题数", "无标注中位", "池内有目标中位", "池内无目标中位",
                                   "有目标对无目标 AUROC"],
                                  [[k, v["unlabelled"], f"{v['median_unlabelled']:.3f}", f"{v['median_in_pool']:.3f}",
                                    f"{v['median_not_in_pool']:.3f}",
                                    f"{v['in_pool_vs_not']['auroc']:.4f} ({v['in_pool_vs_not']['positives']} 对 "
                                    f"{v['in_pool_vs_not']['negatives']})"] for k, v in r["top_score"].items()]))
            else:
                text.append("可答与空题（每题最高分，不选阈值）\n")
                text.append(table(["模型", "AUROC", "可答高于空题", "并列", "总配对"],
                                  [[k, f"{v['auroc']:.4f}", v["wins"], v["ties"],
                                    f"{v['positives']}×{v['negatives']}={v['pairs']}"]
                                   for k, v in r["abstention"].items()]))
            text.append("速度与显存（本轮实测）\n")
            text.append(table(["模型", "精度", "每题 p50 ms", "每题 p95 ms", "配对/秒", "峰值分配 MiB", "峰值保留 MiB",
                               "最长 token", "超 512", "被截断"],
                              [[k, v["dtype"].replace("torch.", ""), f"{v['p50_ms']:.1f}", f"{v['p95_ms']:.1f}",
                                f"{v['pairs_per_second']:.1f}", f"{v['peak_allocated_mib']:.0f}",
                                f"{v['peak_reserved_mib']:.0f}", v["tokens"]["max"], v["tokens"]["over_512"],
                                v["tokens"]["truncated"]] for k, v in r["speed"].items()]))
            if "peers" in r:
                text.append("历史端到端成绩（各系统自己的候选、门槛和展示条数，同一批有标注题，不是精排对比）\n")
                text.append(table(["系统", "Hit@1", "Hit@5", "MRR@5", "找全", "不同证据", "额外正文"],
                                  [[k, pct(m["hit1"], m["n"]), pct(m["hit5"], m["n"]), f"{m['mrr']:.4f}",
                                    pct(m["full"], m["n"]), m["found"], m["extra"]] for k, m in r["peers"].items()]))
    for suite, w in summary.get("widening", {}).items():
        text.append(f"## 扩展池相对固定池 · {names[suite]}\n")
        text.append(f"配对 {w['pool']['pairs']}，每题候选 {w['pool']['min']} 至 {w['pool']['max']} 条；旧池被完整包含 "
                    f"{w['old_pool_kept']} 题；新进入目标 {w['targets_entered']}，离开 {w['targets_left']}；新覆盖 "
                    f"{w['questions_newly_covered']} 题，失去覆盖 {w['questions_no_longer_covered']} 题。\n")
        body = []
        for k, v in w["groups"].items():
            a, c = v["all"], v["previously_covered"]
            body.append([k, f"+{a['hit5']['gained']} / -{a['hit5']['lost']}", f"{a['mrr'][0]:+.4f}",
                         f"+{c['hit5']['gained']} / -{c['hit5']['lost']}", f"+{c['hit1']['gained']} / -{c['hit1']['lost']}",
                         f"+{c['full']['gained']} / -{c['full']['lost']}", f"{c['mrr'][0]:+.4f}",
                         f"{v['newly_covered_hit5']}/{w['questions_newly_covered']}"])
        text.append(table(["模型", "全体 Hit@5 得/失", "全体 ΔMRR@5", "原已覆盖 Hit@5 得/失", "原已覆盖 Hit@1 得/失",
                           "原已覆盖 找全 得/失", "原已覆盖 ΔMRR@5", "新覆盖题命中"], body))
    return "\n".join(text)


def main():
    gold = golds()
    summary = dict(plan_sha256=sha(PLAN), fixtures_file_sha256=sha(FIXTURES))
    judged = {}
    for stage in ("fixed", "wide"):
        if not (OUT / f"pools/{stage}.json").exists():
            continue
        summary[stage], judged[stage], lines = evaluate(stage, gold)
        (OUT / f"per-question-{stage}.jsonl").write_text(
            "".join(json.dumps(x, sort_keys=True) + "\n" for x in lines), encoding="utf-8")
    if "wide" in judged:
        summary["widening"] = widening(gold, judged["fixed"], judged["wide"])
    save(OUT / "summary.json", summary)
    (OUT / "tables.md").write_text(tables(summary), encoding="utf-8")
    print("SUMMARY", sha(OUT / "summary.json"), {s: sorted(summary[s]["locomo"]["metrics"]) for s in judged})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", nargs="?", choices=["pilot"])
    pilot(golds()) if parser.parse_args().step else main()
