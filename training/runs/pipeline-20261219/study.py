"""The offline analyses of the recall pipeline study. `study.py <name>` prints one table and saves it under
results/pipeline-20261219/tables/. Reads gold; loads no model."""
import argparse
import sys

from lab import cut, diverse, fused, judge, order, paired, pool, ranks, reach, total
from pipe import OUT, WORK, cache, golds, libraries, load, save, unit

GOLD = golds()
CONVS = [str(i) for i in range(10)]


def labelled(suite):
    return sorted(k for k, g in GOLD[suite].items() if g["targets"])


def show(title, header, rows):
    print("\n" + title)
    print(" | ".join(str(h) for h in header))
    for r in rows:
        print(" | ".join(str(x) for x in r))


def coverage():
    """How many labelled questions have evidence in the first-stage pool, by depth and store size."""
    out = {}
    depths = (5, 10, 20, 30, 40, 60, 80, 100, 150, 200)
    for suite, scales in (("locomo", (1, 2, 5, 10)), ("lme", (1,))):
        if not (WORK / f"vectors-{suite}.npz").exists():
            continue
        ids = labelled(suite)
        for scale in scales:
            r = ranks(suite, scale)
            rows = []
            for d in depths:
                cells = {}
                for name, ids_of in (("dense", lambda x: pool(x, d, 0)), ("bm25", lambda x: pool(x, 0, d)),
                                     ("both", lambda x: pool(x, d, d)), ("rrf", lambda x: fused(x, d)),
                                     ("rrf2x", lambda x: fused(x, 2 * d))):
                    got = [reach(suite, GOLD[suite][q], ids_of(r[q])) for q in ids]
                    cells[name] = dict(hit=sum(g["hit"] for g in got), full=sum(g["full"] for g in got),
                                       inside=sum(g["inside"] for g in got),
                                       size=round(sum(len(ids_of(r[q])) for q in ids) / len(ids), 1))
                rows.append(dict(depth=d, **cells))
            store = round(sum(r[q]["store"] for q in ids) / len(ids))
            out[f"{suite}-x{scale}"] = dict(questions=len(ids), store=store, rows=rows,
                                            targets=sum(len(GOLD[suite][q]["targets"]) for q in ids))
            show(f"{suite} x{scale}: {len(ids)} labelled questions, about {store} facts a store. "
                 "Cells: questions with any evidence in the pool / with all of it (pool size)",
                 ["depth", "dense", "bm25", "dense+bm25", "rrf top d", "rrf top 2d"],
                 [[x["depth"]] + [f"{x[n]['hit']}/{x[n]['full']} ({x[n]['size']})"
                                  for n in ("dense", "bm25", "both", "rrf", "rrf2x")] for x in rows])
    return out


_HELD = {}


def held(group, variant="plain"):
    if (group, variant) not in _HELD:
        _HELD[group, variant] = cache(group, variant)
    return _HELD[group, variant]


def scored(suite, group, ids_of, scale=1, variant="plain", only=None):
    """{question: its pool ordered by the reranker}, or None when the cache lacks a pair of some pool. *only*: the
    questions to order (the deepest pools were scored for the labelled questions alone)."""
    r, have, out = ranks(suite, scale), held(group, variant), {}
    for q in only or GOLD[suite]:
        ids = ids_of(r[q])
        try:
            out[q] = order(ids, {i: have[(q, i)] for i in ids})
        except KeyError:
            return None
    return out


def top5(suite, ranked, ids=None):
    return {q: judge(suite, GOLD[suite][q], ranked[q][:5]) for q in (ids or labelled(suite))}


def grid():
    """Reranked top five by how many dense and BM25 candidates the reranker reads (pure ranking, no threshold)."""
    out = {}
    for suite in ("locomo", "lme"):
        if not (WORK / f"vectors-{suite}.npz").exists():
            continue
        ids, r = labelled(suite), ranks(suite)
        for group in ("i2b-base", "q06-lora", "hs"):
            rows = []
            for dense, sparse in ((5, 0), (10, 0), (20, 0), (40, 0), (60, 0), (100, 0), (0, 20), (5, 5), (10, 5),
                                  (10, 10), (20, 5), (20, 10), (20, 20), (40, 10), (40, 20), (40, 40), (60, 20),
                                  (60, 60), (100, 20), (100, 100)):
                ranked = scored(suite, group, lambda x: pool(x, dense, sparse), only=ids)
                if ranked is None:
                    continue
                t = total(list(top5(suite, ranked).values()))
                got = [reach(suite, GOLD[suite][q], pool(r[q], dense, sparse)) for q in ids]
                rows.append(dict(dense=dense, sparse=sparse, pairs=round(sum(len(ranked[q]) for q in ids) / len(ids), 1),
                                 ceiling=sum(g["hit"] for g in got), full_ceiling=sum(g["full"] for g in got), **t))
            out[f"{suite}/{group}"] = rows
            show(f"{suite} {group}: top five after reranking, {len(ids)} labelled questions",
                 ["dense", "bm25", "pairs", "ceiling", "hit@5", "lost in rerank", "hit@1", "full", "full ceiling", "mrr"],
                 [[x["dense"], x["sparse"], x["pairs"], x["ceiling"], x["hit"], x["ceiling"] - x["hit"], x["hit1"],
                   x["full"], x["full_ceiling"], x["mrr"]] for x in rows])
    return out


def budget():
    """One budget of pairs, spent three ways: dense only, half and half, or the best of a rank fusion."""
    out = {}
    for suite in ("locomo", "lme"):
        if not (WORK / f"vectors-{suite}.npz").exists():
            continue
        rows = []
        for b in (5, 10, 15, 20, 30, 40, 60, 80, 100):
            row = dict(budget=b)
            for name, ids_of in (("dense", lambda x: pool(x, b, 0)), ("split", lambda x: pool(x, b, b)[:b]),
                                 ("half", lambda x: pool(x, (b + 1) // 2, b // 2)),
                                 ("rrf", lambda x: fused(x, b)), ("rrf-d2", lambda x: fused(x, b, weights=(2.0, 1.0)))):
                ranked = scored(suite, "i2b-base", ids_of, only=labelled(suite))
                if ranked is not None:
                    row[name] = total(list(top5(suite, ranked).values()))
            rows.append(row)
        out[suite] = rows
        names = ("dense", "half", "rrf", "rrf-d2")
        show(f"{suite} i2b-base: hit@5 / full for one budget of pairs", ["budget", *names],
             [[x["budget"]] + [f"{x[n]['hit']}/{x[n]['full']}" if n in x else "-" for n in names] for x in rows])
    return out


RULES = ([("fill", k) for k in (1, 2, 3, 5)] + [("floor", t) for t in (-1, 0, 1, 2, 3, 4, 5)]
         + [("first+floor", t) for t in (0, 1, 2, 3, 4)] + [("gap", d) for d in (0.5, 1, 1.5, 2, 2.5, 3, 4)]
         + [("gap+floor", (d, t)) for d in (1.5, 2, 2.5, 3) for t in (-1, 0, 1)])


def rules(group="i2b-base", dense=20, sparse=20):
    """What a display rule costs and gives once the reranker has ordered the pool: hits against bodies shown."""
    out = {}
    for suite in ("locomo", "lme"):
        if not (WORK / f"vectors-{suite}.npz").exists():
            continue
        ranked = scored(suite, group, lambda x: pool(x, dense, sparse))
        if ranked is None:
            continue
        have, gold = held(group), GOLD[suite]
        ids, rest = labelled(suite), sorted(q for q in gold if not gold[q]["targets"])
        rows = []
        for rule, value in RULES:
            given = {q: cut(ranked[q], {i: have[(q, i)] for i in ranked[q][:5]}, rule, value) for q in gold}
            t = total([judge(suite, gold[q], given[q]) for q in ids])
            halves = [sum(judge(suite, gold[q], given[q])["hit"] for q in ids
                          if (gold[q]["conv"] in CONVS[:5]) == first) for first in (True, False)] \
                if suite == "locomo" else None
            rows.append(dict(rule=rule, value=value, **t, halves=halves,
                             rest_answered=sum(bool(given[q]) for q in rest),
                             rest_bodies=sum(len(given[q]) for q in rest)))
        out[suite] = dict(labelled=len(ids), rest=len(rest), rows=rows)
        show(f"{suite} {group} on dense {dense} + bm25 {sparse}: {len(ids)} labelled, {len(rest)} other questions",
             ["rule", "hit", "full", "evidence", "extra bodies", "bodies", "latest", "others answered", "their bodies",
              "hits by half"],
             [[f"{x['rule']} {x['value']}", x["hit"], x["full"], x["found"], x["extra"], x["shown"], x["latest"],
               x["rest_answered"], x["rest_bodies"], x["halves"]] for x in rows])
    return out


def bodies(suite):
    """{question key: {doc key: text}} of the question's own store."""
    out = {}
    for lib in libraries()[suite]:
        for q in lib["queries"]:
            out[q["key"]] = lib["facts"]
    return out


def dedupe(group="i2b-base", dense=20, sparse=20):
    """How alike the five best bodies are, and what choosing for difference does to finding all the evidence."""
    import numpy as np
    from lab import vectors
    from pipe import text_id, unit
    out = {}
    for suite in ("locomo", "lme"):
        ranked = scored(suite, group, lambda x: pool(x, dense, sparse))
        if ranked is None:
            continue
        have, gold, text = held(group), GOLD[suite], bodies(suite)
        row, matrix = vectors(suite)
        ids = labelled(suite)
        many = [q for q in ids if len(gold[q]["targets"]) > 1]

        def cos_of(q):
            return lambda a, b: float(matrix[row[text_id(text[q][a])]] @ matrix[row[text_id(text[q][b])]])

        alike = dict(same_text=0, same_unit=0, **{f"cos>={c}": 0 for c in (.8, .9, .95)})
        for q in gold:
            five, cos = ranked[q][:5], cos_of(q)
            pairs = [(a, b) for n, a in enumerate(five) for b in five[n + 1:]]
            alike["same_text"] += any(text[q][a] == text[q][b] for a, b in pairs)
            alike["same_unit"] += any(unit(suite, a) == unit(suite, b) for a, b in pairs)
            for c in (.8, .9, .95):
                alike[f"cos>={c}"] += any(cos(a, b) >= c for a, b in pairs)
        rows = []
        variants = [("top five", lambda q: ranked[q][:5])]
        for read in (10, 20):
            for w in (1, 2, 4, 8):
                variants.append((f"mmr {w} of {read}", lambda q, w=w, read=read: diverse(
                    ranked[q], {i: have[(q, i)] for i in ranked[q][:read]}, cos_of(q), w, read)))
        if suite == "lme":  # one slice a turn: the later slices of a turn already shown give their place away
            def one_a_turn(q):
                seen, kept = set(), []
                for i in ranked[q]:
                    if unit(suite, i) not in seen:
                        seen.add(unit(suite, i))
                        kept.append(i)
                return kept[:5]
            variants.append(("one slice a turn", one_a_turn))
        base = None
        for name, pick in variants:
            judged = {q: judge(suite, gold[q], pick(q)) for q in ids}
            base = base or judged
            rows.append(dict(name=name, **total(list(judged.values())),
                             many_full=sum(judged[q]["full"] for q in many),
                             full_vs_top=paired(judged, base, "full"), hit_vs_top=paired(judged, base)))
        out[suite] = dict(questions=len(gold), alike=alike, several_targets=len(many), rows=rows)
        show(f"{suite} {group} on dense {dense} + bm25 {sparse}: of {len(gold)} questions, top fives holding a pair "
             f"that is alike: {alike}. {len(many)} labelled questions need several bodies.",
             ["choice", "hit", "full", "full (several)", "evidence", "full vs top five", "hit vs top five"],
             [[x["name"], x["hit"], x["full"], x["many_full"], x["found"],
               f"+{x['full_vs_top']['gained']}/-{x['full_vs_top']['lost']}",
               f"+{x['hit_vs_top']['gained']}/-{x['hit_vs_top']['lost']}"] for x in rows])
    return out


def scaling():
    """Dense depth against store size. Smaller stores of one conversation by thinning its other bodies (exact:
    the bodies ahead of the best evidence each stay with probability f), larger ones by merging conversations."""
    import numpy as np
    from math import comb
    from lab import vectors
    from pipe import text_id
    suite, gold = "locomo", GOLD["locomo"]
    ids, text = labelled(suite), bodies(suite)
    row, matrix = vectors(suite)
    ahead, sizes, questions = [], [], {lib["queries"][0]["key"].split("/")[0]: lib for lib in libraries()[suite]}
    for conv, lib in questions.items():
        keys = sorted(lib["facts"])
        mat = matrix[[row[text_id(lib["facts"][k])] for k in keys]]
        at = {k: n for n, k in enumerate(keys)}
        for q in lib["queries"]:
            if not gold[q["key"]]["targets"]:
                continue
            sims = mat @ matrix[row[text_id(q["q"])]]
            best = max(sims[at[t]] for t in gold[q["key"]]["targets"] if t in at)
            ahead.append(int((sims > best).sum()))  # bodies that are not evidence and rank before the best evidence
            sizes.append(len(keys))
    depths, rows = (5, 10, 20, 40, 60, 100), []
    for f in (1 / 8, 1 / 4, 1 / 2, 1):
        hits = [sum(sum(comb(a, k) * f ** k * (1 - f) ** (a - k) for k in range(min(a, d - 1) + 1)) for a in ahead)
                for d in depths]
        rows.append(dict(store=round(f * sum(sizes) / len(sizes)), how="thinned" if f < 1 else "one conversation",
                         hits=[round(h) for h in hits]))
    for scale in (2, 5, 10):
        r = ranks(suite, scale)
        rows.append(dict(store=round(sum(r[q]["store"] for q in ids) / len(ids)), how=f"{scale} conversations merged",
                         hits=[sum(reach(suite, gold[q], pool(r[q], d, 0))["hit"] for q in ids) for d in depths]))
    need = {}
    for share in (.80, .85, .90):
        need[str(share)] = []
        for x in rows[:4]:
            f = x["store"] / rows[3]["store"]
            d = next((d for d in range(1, 400) if sum(
                sum(comb(a, k) * f ** k * (1 - f) ** (a - k) for k in range(min(a, d - 1) + 1)) for a in ahead)
                >= share * len(ahead)), None)
            need[str(share)].append(d)
    show(f"locomo dense only: of {len(ids)} labelled questions, how many have evidence within the depth",
         ["facts in store", "how", *[f"top {d}" for d in depths]], [[x["store"], x["how"], *x["hits"]] for x in rows])
    show("depth that reaches a share of the questions, same-topic stores", ["share", *[x["store"] for x in rows[:4]]],
         [[k, *v] for k, v in need.items()])
    return dict(depths=depths, rows=rows, need=need)


def calibrate(share=0.99):
    """The gap of each reranker: the smallest one that keeps *share* of the hits of showing five, chosen on LoCoMo
    conversations 0-4 and read on conversations 5-9 and on LongMemEval. Logit scales differ between models, so the
    gap is a constant of the model, like the display threshold of judged recall."""
    out, table = {}, []
    gaps = [x / 2 for x in range(1, 33)]
    for group, dense, sparse in (("i2b-base", 20, 20), ("i2b-lora", 20, 20), ("i2b-e2-int8", 20, 20),
                                 ("i2b-e2-bf16", 20, 20), ("i2b-e3-int8", 20, 20), ("q06-lora", 20, 20),
                                 ("q06-daily", 20, 20), ("hs", 20, 20), ("i2b-base", 5, 5), ("i2b-lora", 5, 5)):
        ranked = scored("locomo", group, lambda x: pool(x, dense, sparse))
        if ranked is None:
            continue
        have, gold = held(group), GOLD["locomo"]
        halves = [[q for q in labelled("locomo") if (gold[q]["conv"] in CONVS[:5]) == first] for first in (True, False)]

        def tally(ids, rule, value):
            return total([judge("locomo", gold[q], cut(ranked[q], {i: have[(q, i)] for i in ranked[q][:5]}, rule,
                                                         value)) for q in ids])

        five = [tally(ids, "fill", 5) for ids in halves]
        chosen = next((g for g in gaps if tally(halves[0], "gap", g)["hit"] >= share * five[0]["hit"]), gaps[-1])
        test = tally(halves[1], "gap", chosen)
        row = dict(group=group, dense=dense, sparse=sparse, gap=chosen, dev_five=five[0]["hit"],
                   dev=tally(halves[0], "gap", chosen)["hit"], test_five=five[1]["hit"], test=test["hit"],
                   test_five_extra=five[1]["extra"], test_extra=test["extra"])
        lme = scored("lme", group, lambda x: pool(x, dense, sparse) if (dense, sparse) != (5, 5) else pool(x, 0, 10))
        if lme is not None:
            h, g = held(group), GOLD["lme"]
            given = {q: cut(lme[q], {i: h[(q, i)] for i in lme[q][:5]}, "gap", chosen) for q in g}
            t = total([judge("lme", g[q], given[q]) for q in labelled("lme")])
            row.update(lme_hit=t["hit"], lme_full=t["full"], lme_latest=t["latest"], lme_extra=t["extra"],
                       lme_empty_bodies=sum(len(given[q]) for q in g if g[q]["abstain"]))
        table.append(row)
        out[f"{group}@{dense}+{sparse}"] = row
    show(f"gap keeping {share:.0%} of the hits of showing five, chosen on conversations 0-4",
         ["model", "pool", "gap", "dev hits (five)", "test hits (five)", "test extra bodies (five)",
          "lme hit/full/latest", "lme extra", "lme bodies on empty questions"],
         [[x["group"], f"{x['dense']}+{x['sparse']}", x["gap"], f"{x['dev']} ({x['dev_five']})",
           f"{x['test']} ({x['test_five']})", f"{x['test_extra']} ({x['test_five_extra']})",
           f"{x.get('lme_hit')}/{x.get('lme_full')}/{x.get('lme_latest')}", x.get("lme_extra"),
           x.get("lme_empty_bodies")] for x in table])
    return out


def cascade(dense=60, sparse=20):
    """A deep pool read in two steps: a cheap order picks which bodies the 2B judge reads. Everything is inside
    dense *dense* + bm25 *sparse*, which 2B scored whole, so each row can be compared with reading all of it."""
    out = {}
    for suite in ("locomo", "lme"):
        big, small = held("i2b-base"), held("hs")
        r, gold, ids = ranks(suite), GOLD[suite], labelled(suite)
        if any((q, i) not in big for q in ids for i in pool(r[q], dense, sparse)):
            continue
        rows = []

        def add(name, pick):
            judged, pairs = {}, 0
            for q in ids:
                chosen = pick(q)
                pairs += len(chosen)
                judged[q] = judge(suite, gold[q], order(chosen, {i: big[(q, i)] for i in chosen})[:5])
            rows.append(dict(name=name, pairs=round(pairs / len(ids), 1), **total(list(judged.values())),
                             ceiling=sum(reach(suite, gold[q], pick(q))["hit"] for q in ids)))
            return judged

        whole = add(f"all of dense {dense} + bm25 {sparse}", lambda q: pool(r[q], dense, sparse))
        add("dense 20 + bm25 20", lambda q: pool(r[q], 20, 20))
        add("dense 20 + bm25 10", lambda q: pool(r[q], 20, 10))
        add("dense 40 + bm25 10", lambda q: pool(r[q], 40, 10))
        add("dense 60 + bm25 10", lambda q: pool(r[q], 60, 10))
        for k in (10, 20, 30, 40):
            add(f"hs best {k} of the pool", lambda q, k=k: order(pool(r[q], dense, sparse), {
                i: small[(q, i)] for i in pool(r[q], dense, sparse)})[:k])
            inside = lambda q: set(pool(r[q], dense, sparse))  # noqa: E731
            add(f"rank fusion best {k} of the pool",
                lambda q, k=k: [i for i in fused(r[q], 400) if i in inside(q)][:k])
        hs_alone = {q: judge(suite, gold[q], order(pool(r[q], dense, sparse), {
            i: small[(q, i)] for i in pool(r[q], dense, sparse)})[:5]) for q in ids}
        rows.append(dict(name="hs alone on the pool, its own five", pairs=0, **total(list(hs_alone.values())),
                         ceiling=rows[0]["ceiling"]))
        out[suite] = rows
        show(f"{suite}: which bodies 2B reads, {len(ids)} labelled questions",
             ["read by 2B", "2B pairs", "evidence in what it read", "hit@5", "hit@1", "full", "mrr"],
             [[x["name"], x["pairs"], x["ceiling"], x["hit"], x["hit1"], x["full"], x["mrr"]] for x in rows])
    return out


def second(seeds=2, dense=20, sparse=20, read=10):
    """A second reading with the first bodies attached to the question (ask.context): does the judge then find the
    rest of the evidence, or tell what repeats the bodies it already has?"""
    out, variant = {}, f"ctx{seeds}@{dense}+{sparse}"
    for suite in ("locomo", "lme"):
        first, again = held("i2b-base"), held("i2b-base", variant)
        ranked = scored(suite, "i2b-base", lambda x: pool(x, dense, sparse))
        gold, ids = GOLD[suite], labelled(suite)
        if any((q, i) not in again for q in ids for i in ranked[q][seeds:seeds + read]):
            continue
        many = [q for q in ids if len(gold[q]["targets"]) > 1]
        rows = []

        def add(name, pick):
            judged = {q: judge(suite, gold[q], pick(q)) for q in ids}
            rows.append(dict(name=name, **total(list(judged.values())), many_full=sum(judged[q]["full"] for q in many),
                             many_found=sum(judged[q]["found"] for q in many)))
            return judged

        def reread(q, keep):
            rest = ranked[q][seeds:seeds + read]
            return ranked[q][:seeds] + order(rest, {i: again[(q, i)] for i in rest})[:keep]

        def gapped(q, gap=2.0):
            return cut(ranked[q], {i: first[(q, i)] for i in ranked[q][:5]}, "gap", gap)

        top = add("first reading, five", lambda q: ranked[q][:5])
        both = add(f"{seeds} of the first + 3 by the second", lambda q: reread(q, 3))
        add("first reading, gap 2", gapped)
        for floor in (5, 4, 3, 2):
            def extended(q, floor=floor):
                shown = gapped(q)
                rest = [i for i in ranked[q][seeds:seeds + read] if i not in shown]
                more = [i for i in order(rest, {i: again[(q, i)] for i in rest}) if again[(q, i)] >= floor]
                return (shown + more)[:5]
            add(f"gap 2, then second reading from {floor}", extended)
        out[suite] = dict(rows=rows, several=len(many), full_vs_first=paired(both, top, "full"),
                          hit_vs_first=paired(both, top))
        show(f"{suite}: second reading with {seeds} bodies attached, next {read} read again. "
             f"{len(many)} questions need several bodies. Replacing against the first five: full "
             f"{out[suite]['full_vs_first']}, hit {out[suite]['hit_vs_first']}",
             ["choice", "hit", "full", "full (several)", "evidence (several)", "evidence", "extra bodies"],
             [[x["name"], x["hit"], x["full"], x["many_full"], x["many_found"], x["found"], x["extra"]] for x in rows])
    return out


def e2e():
    """The product's own answers (e2e.py): usual judged layout against wide recall, question by question, and the
    wide pool replayed under other display rules from the readings the judge really gave."""
    import numpy as np
    out = {}
    for folder, suite in [(f, s) for f in sorted((OUT / "e2e").glob("*")) for s in ("locomo", "lme")]:
        files, gold = sorted(folder.glob(f"{suite}-*.json")), GOLD[suite]
        if not files:
            continue
        data = {}
        for f in files:
            data.update(load(f)["rows"])
        ids = [q for q in labelled(suite) if q in data]
        rest = [q for q in data if not gold[q]["targets"]]
        rows, judged = [], {}

        def add(name, pick, ms=None, pairs=None):
            judged[name] = {q: judge(suite, gold[q], pick(q)) for q in ids}
            row = dict(name=name, **total(list(judged[name].values())), rest_bodies=sum(len(pick(q)) for q in rest),
                       rest_answered=sum(bool(pick(q)) for q in rest))
            if ms:
                row.update(p50_ms=round(float(np.percentile(ms, 50))), p95_ms=round(float(np.percentile(ms, 95))),
                           pairs=round(sum(pairs) / len(pairs), 1))
            rows.append(row)

        def read(q, arm):
            return {d: s for call in data[q][arm]["judge"] for d, s, _ in call["rows"] if s is not None}

        both = all("usual" in row for row in data.values())  # a judge the usual layout was not fitted for: wide only
        for arm in ("usual", "wide") if both else ("wide",):
            add(arm, lambda q, arm=arm: data[q][arm]["shown"][:5], [data[q][arm]["ms"] for q in data],
                [len(read(q, arm)) for q in data])
        add("wide pool, best five", lambda q: order(list(read(q, "wide")), read(q, "wide"))[:5])
        add("wide pool, best three", lambda q: order(list(read(q, "wide")), read(q, "wide"))[:3])
        if both:
            add("usual plus its pointers", lambda q: (data[q]["usual"]["shown"] + data[q]["usual"]["pointers"])[:5])
        else:
            judged["usual"] = judged["wide"]
        against = {}
        for peer in ("hindsight-local", "ledger", "ledger-2b-bf16", "mem0-plus"):
            if all(peer in gold[q]["peers"] for q in data):
                add(f"archived {peer}", lambda q, peer=peer: gold[q]["peers"][peer][:5])
                convs = sorted({gold[q]["conv"] for q in ids})
                per = [sum(judged["wide"][q]["hit"] - judged[f"archived {peer}"][q]["hit"] for q in ids
                           if gold[q]["conv"] == c) for c in convs]
                against[peer] = dict(hit=paired(judged["wide"], judged[f"archived {peer}"]),
                                     full=paired(judged["wide"], judged[f"archived {peer}"], "full"),
                                     libraries=dict(won=sum(x > 0 for x in per), lost=sum(x < 0 for x in per),
                                                    level=sum(x == 0 for x in per)))
        names = dict(evidence=0, evidence_refused=0, other=0, other_refused=0)
        for q in ids:
            for doc, fits in zip(data[q]["wide"]["shown"], data[q]["wide"]["names_fit"]):
                kind = "evidence" if unit(suite, doc) in gold[q]["targets"] else "other"
                names[kind] += 1
                names[kind + "_refused"] += not fits
        reached = sum(reach(suite, gold[q], read(q, "wide"))["hit"] for q in ids)
        name = f"{folder.name}/{suite}"
        out[name] = dict(questions=len(data), labelled=len(ids), libraries=len(files), rows=rows,
                                wide_vs_usual=paired(judged["wide"], judged["usual"]),
                                wide_full_vs_usual=paired(judged["wide"], judged["usual"], "full"),
                                names_fit_on_wide_bodies=names, evidence_among_what_wide_read=reached,
                                wide_against_archived=against)
        show(f"e2e {name}: {len(files)} libraries, {len(ids)} labelled and {len(rest)} other questions. "
             f"Wide against usual: hit {out[name]['wide_vs_usual']}, full "
             f"{out[name]['wide_full_vs_usual']}. Evidence among what wide read: {reached}. "
             f"The base's name check on the bodies wide showed: {names}. Wide against the archived systems: {against}",
             ["arm", "hit", "hit@1", "full", "latest", "evidence", "extra bodies", "others answered", "their bodies",
              "pairs read", "p50 ms", "p95 ms"],
             [[x["name"], x["hit"], x["hit1"], x["full"], x["latest"], x["found"], x["extra"], x["rest_answered"],
               x["rest_bodies"], x.get("pairs", ""), x.get("p50_ms", ""), x.get("p95_ms", "")] for x in rows])
    return out


def merged():
    """The ten LoCoMo conversations as one store of 5,882 facts: the same pool sizes and display rule as in a
    store of one conversation."""
    suite, gold, ids, rows = "locomo", GOLD["locomo"], labelled("locomo"), []
    have = held("i2b-base")
    for scale in (1, 10):
        ranked = scored(suite, "i2b-base", lambda x: pool(x, 20, 20), scale)
        if ranked is None:
            continue
        r = ranks(suite, scale)
        for name, pick in (("five", lambda q: ranked[q][:5]),
                           ("gap 2", lambda q: cut(ranked[q], {i: have[(q, i)] for i in ranked[q][:5]}, "gap", 2.0))):
            t = total([judge(suite, gold[q], pick(q)) for q in ids])
            rows.append(dict(store=round(sum(r[q]["store"] for q in ids) / len(ids)), rule=name, **t,
                             ceiling=sum(reach(suite, gold[q], ranked[q])["hit"] for q in ids),
                             foreign=sum(i.split("|")[0] != gold[q]["conv"] for q in ids for i in pick(q))))
    show("locomo i2b-base on dense 20 + bm25 20, one conversation a store against all ten in one",
         ["facts in store", "shown", "evidence in pool", "hit", "hit@1", "full", "extra bodies",
          "bodies of another conversation"],
         [[x["store"], x["rule"], x["ceiling"], x["hit"], x["hit1"], x["full"], x["extra"], x["foreign"]] for x in rows])
    return rows


def product(group="i2b-base", gap=3.0, floor=-2.5):
    """The layout the product code builds (engine/semantic/wide_recall.py), replayed offline: dense depth as a
    share of the store between two bounds, ten BM25 candidates, the judge's order, the gap and the floor."""
    out = {}
    for suite in ("locomo", "lme"):
        gold, r, have = GOLD[suite], ranks(suite), held(group)
        ids, rest = labelled(suite), sorted(q for q in GOLD[suite] if not GOLD[suite][q]["targets"])
        rows = []
        for name, depth in (("dense 10", lambda n: 10), ("dense 20", lambda n: 20), ("dense 40", lambda n: 40),
                            ("3.5% of the store, 10 to 40", lambda n: max(10, min(40, round(.035 * n)))),
                            ("7% of the store, 10 to 40", lambda n: max(10, min(40, round(.07 * n)))),
                            ("7% of the store, 10 to 60", lambda n: max(10, min(60, round(.07 * n))))):
            def read(asked):
                return {q: order(pool(r[q], depth(r[q]["store"]), 10),
                                 {i: have[(q, i)] for i in pool(r[q], depth(r[q]["store"]), 10)}) for q in asked}
            try:
                ranked = read(ids)
            except KeyError:
                continue
            try:
                ranked.update(read(rest))
            except KeyError:  # this depth was scored for the labelled questions only
                rest = []
            given = {q: [i for i in cut(ranked[q], {i: have[(q, i)] for i in ranked[q][:5]}, "gap", gap)
                         if floor is None or have[(q, i)] >= floor] for q in ranked}
            t = total([judge(suite, gold[q], given[q]) for q in ids])
            five = total([judge(suite, gold[q], ranked[q][:5]) for q in ids])
            rows.append(dict(depth=name, pairs=round(sum(len(ranked[q]) for q in ids) / len(ids), 1), **t,
                             five_hit=five["hit"], five_full=five["full"], five_extra=five["extra"],
                             rest_answered=sum(bool(given[q]) for q in rest) if rest else None,
                             rest_bodies=sum(len(given[q]) for q in rest) if rest else None))
            rest = sorted(q for q in gold if not gold[q]["targets"])
        out[suite] = rows
        show(f"{suite} {group}: the product's wide layout, gap {gap} floor {floor}; {len(ids)} labelled and "
             f"{len(rest)} other questions",
             ["dense depth", "pairs", "hit", "full", "latest", "extra bodies", "others answered", "their bodies",
              "showing five: hit / full / extra"],
             [[x["depth"], x["pairs"], x["hit"], x["full"], x["latest"], x["extra"], x["rest_answered"],
               x["rest_bodies"], f"{x['five_hit']} / {x['five_full']} / {x['five_extra']}"] for x in rows])
    return out


def near(dense=20, sparse=20):
    """The turns stored just before and after the best five of the first reading (ask.near), added to the pool:
    read plainly like every other body, or with the two best bodies attached to the question."""
    from ask import neighbours
    suite, gold, ids, text = "locomo", GOLD["locomo"], labelled("locomo"), bodies("locomo")
    plain, context = held("i2b-base"), held("i2b-base", f"ctx2@{dense}+{sparse}")
    ranked = scored(suite, "i2b-base", lambda x: pool(x, dense, sparse), only=ids)
    many = [q for q in ids if len(gold[q]["targets"]) > 1]
    rows = []

    def add(name, pick, extra_pairs=0.0):
        judged = {q: judge(suite, gold[q], pick(q)) for q in ids}
        rows.append(dict(name=name, pairs=round(extra_pairs, 1), **total(list(judged.values())),
                         many_full=sum(judged[q]["full"] for q in many)))
        return judged

    def around(q, window):
        return [i for i in neighbours(ranked[q][:5], window, text[q]) if i not in ranked[q]]

    def gapped(ids_, scores, gap=3.0, floor=-1.5):
        return [i for i in cut(ids_, scores, "gap", gap) if scores[i] >= floor]

    base = add("pool alone, five", lambda q: ranked[q][:5])
    add("pool alone, gap 3", lambda q: gapped(ranked[q], {i: plain[(q, i)] for i in ranked[q][:5]}))
    out = {}
    for window in (1, 2):
        if any((q, i) not in plain for q in ids for i in around(q, window)):
            continue
        size = sum(len(around(q, window)) for q in ids) / len(ids)
        ceiling = sum(reach(suite, gold[q], ranked[q] + around(q, window))["hit"] for q in ids)
        full = sum(reach(suite, gold[q], ranked[q] + around(q, window))["full"] for q in ids)

        def together(q, window=window):
            ids_ = ranked[q] + around(q, window)
            return order(ids_, {i: plain[(q, i)] for i in ids_})

        wide = add(f"with neighbours within {window}, five", lambda q: together(q)[:5], size)
        add(f"with neighbours within {window}, gap 3",
            lambda q: gapped(together(q), {i: plain[(q, i)] for i in together(q)[:5]}), size)
        for least in (4, 3, 2) if all((q, i) in context for q in ids for i in around(q, window)) else ():
            def attached(q, window=window, least=least):
                shown = gapped(ranked[q], {i: plain[(q, i)] for i in ranked[q][:5]})
                near_ = around(q, window)
                more = [i for i in order(near_, {i: context[(q, i)] for i in near_}) if context[(q, i)] >= least]
                return (shown + more)[:5]
            add(f"gap 3, then neighbours within {window} read with the best two attached, from {least}", attached, size)
        out[str(window)] = dict(extra_pairs=round(size, 1), ceiling=ceiling, full_ceiling=full,
                                hit_vs_pool=paired(wide, base), full_vs_pool=paired(wide, base, "full"))
    show(f"locomo i2b-base, dense {dense} + bm25 {sparse} and the neighbours of its best five. "
         f"{len(many)} questions need several bodies. {out}",
         ["shown", "more pairs", "hit", "full", "full (several)", "evidence", "extra bodies"],
         [[x["name"], x["pairs"], x["hit"], x["full"], x["many_full"], x["found"], x["extra"]] for x in rows])
    return dict(rows=rows, windows=out)


def near_deep():
    """The same on the pool the product builds for a store of this size (dense 40 + bm25 10)."""
    return near(40, 10)


def knob(group="i2b-base"):
    """The gap and the floor replayed on what the judge really read in the end-to-end runs: what each setting
    would have shown, on both sets, and how often the replay equals what the product showed."""
    out = {}
    for suite in ("locomo", "lme"):
        data, gold = {}, GOLD[suite]
        for f in sorted((OUT / "e2e" / group).glob(f"{suite}-*.json")):
            data.update(load(f)["rows"])
        if not data:
            continue
        ids, rest = [q for q in labelled(suite) if q in data], [q for q in data if not gold[q]["targets"]]
        read = {q: {d: s for call in data[q]["wide"]["judge"] for d, s, _ in call["rows"] if s is not None}
                for q in data}
        ranked = {q: order(list(read[q]), read[q]) for q in data}
        rows = []
        for gap in (2.0, 3.0, 3.5, 4.0, 5.0, 99.0):
            for floor in (-1.5, -2.5, None):
                given = {q: [i for i in cut(ranked[q], read[q], "gap", gap) if floor is None or read[q][i] >= floor]
                         for q in data}
                rows.append(dict(gap=gap, floor=floor, **total([judge(suite, gold[q], given[q]) for q in ids]),
                                 rest_answered=sum(bool(given[q]) for q in rest),
                                 rest_bodies=sum(len(given[q]) for q in rest),
                                 as_run=sum(given[q] == data[q]["wide"]["shown"] for q in data)))
        out[suite] = dict(questions=len(data), labelled=len(ids), rows=rows)
        show(f"{suite} {group}: display settings replayed on the end-to-end readings, {len(ids)} labelled and "
             f"{len(rest)} other questions",
             ["gap", "floor", "hit", "full", "latest", "extra bodies", "others answered", "their bodies",
              "same as the run showed"],
             [[x["gap"], x["floor"], x["hit"], x["full"], x["latest"], x["extra"], x["rest_answered"],
               x["rest_bodies"], f"{x['as_run']}/{len(data)}"] for x in rows])
    return out


GAPS = {"i2b-base": (3.0, -2.5), "q06-daily": (5.5, None), "hs": (6.0, None)}  # wide_recall.RULES; hs: calibrate


def shown_by(group, ids, scores):
    gap, floor = GAPS[group]
    return [i for i in cut(ids, scores, "gap", gap) if floor is None or scores[i] >= floor]


def languages():
    """The small cross-encoder on the repository's multilingual development questions (J-dev: about ten candidates
    a question), by the language of the question: alone, and choosing what the 2B judge reads."""
    import re
    from pipe import ROOT

    def lang(text):
        return "zh" if re.search("[一-鿿]", text) else "ru" if re.search("[Ѐ-ӿ]", text) else "en"

    data = [r for r in load(ROOT / "benchmarks/results/scenario-v1/b1/jdev.json") if r["docs"]]
    have = {g: held(g) for g in GAPS}
    out, table = {}, []
    for tongue in ("zh", "ru", "en", "all"):
        rows = [r for r in data if tongue in ("all", lang(r["q"]))]
        yes, no = [r for r in rows if r["targets"]], [r for r in rows if not r["targets"]]
        for name in ("i2b-base", "q06-daily", "hs", "hs picks 5, 2B reads them", "hs picks 3, 2B reads them"):
            judge_, picker = ("i2b-base", "hs") if name.startswith("hs picks") else (name, None)
            keep = int(name.split()[2].rstrip(",")) if picker else None
            first = third = hits = wrong = kept = 0
            tops = {True: [], False: []}
            given_empty = bodies_empty = 0
            for r in rows:
                q, ids = "jdev/" + r["key"], [d["key"] for d in r["docs"]]
                if picker:
                    ids = order(ids, {i: have[picker][(q, i)] for i in ids})[:keep]
                scores = {i: have[judge_][(q, i)] for i in ids}
                ranked, target = order(ids, scores), set(r["targets"])
                shown = shown_by(judge_, ranked, scores)
                tops[bool(target)].append(scores[ranked[0]])
                if target:
                    kept += bool(target & set(ids))
                    best = max((scores[i] for i in ids if i in target), default=float("-inf"))
                    first += best > max((scores[i] for i in ids if i not in target), default=float("-inf"))
                    third += bool(target & set(ranked[:3]))
                    hits += bool(target & set(shown))
                    wrong += len([i for i in shown if i not in target])
                else:
                    given_empty += bool(shown)
                    bodies_empty += len(shown)
            wins = sum(a > b for a in tops[True] for b in tops[False]) + sum(
                a == b for a in tops[True] for b in tops[False]) / 2
            row = dict(language=tongue, judge=name, answerable=len(yes), empty=len(no), target_kept=kept,
                       target_first=first, target_in_three=third, shown_hit=hits, shown_wrong=wrong,
                       empty_given=given_empty, empty_bodies=bodies_empty,
                       auroc=round(wins / (len(yes) * len(no)), 3) if yes and no else None)
            table.append(row)
            out[f"{tongue}/{name}"] = row
    show("J-dev by the question's language (en questions are asked of Russian and Chinese notes)",
         ["language", "read by", "answerable", "target among what was read", "target above every other",
          "target in the best 3", "hit under its gap", "other bodies shown", "empty questions given a body",
          "their bodies", "answerable against empty (AUROC)"],
         [[x["language"], x["judge"], x["answerable"], x["target_kept"], x["target_first"], x["target_in_three"],
           x["shown_hit"], x["shown_wrong"], f"{x['empty_given']}/{x['empty']}", x["empty_bodies"], x["auroc"]]
          for x in table])
    return out


def small():
    """A machine without the 2B judge: the small cross-encoder alone on the wide pool, under its own gap, beside
    the 0.6B with the shipped adapter and the 2B base on the same pool (offline, dense 20 + bm25 10)."""
    out = {}
    for suite in ("locomo", "lme"):
        gold, r = GOLD[suite], ranks(suite)
        ids, rest = labelled(suite), sorted(q for q in GOLD[suite] if not GOLD[suite][q]["targets"])
        rows = []
        for group, dense, sparse in (("hs", 20, 10), ("hs", 40, 10), ("hs", 60, 20), ("q06-daily", 20, 10),
                                     ("i2b-base", 20, 10), ("i2b-base", 40, 10)):
            have = held(group)
            asked = ids + rest if all((q, i) in have for q in rest for i in pool(r[q], dense, sparse)) else ids
            if any((q, i) not in have for q in ids for i in pool(r[q], dense, sparse)):
                continue
            ranked = {q: order(pool(r[q], dense, sparse), {i: have[(q, i)] for i in pool(r[q], dense, sparse)})
                      for q in asked}
            given = {q: shown_by(group, ranked[q], {i: have[(q, i)] for i in ranked[q][:5]}) for q in asked}
            five = total([judge(suite, gold[q], ranked[q][:5]) for q in ids])
            t = total([judge(suite, gold[q], given[q]) for q in ids])
            others = [q for q in rest if q in given]
            rows.append(dict(judge=group, dense=dense, sparse=sparse, gap=GAPS[group][0],
                             pairs=round(sum(len(ranked[q]) for q in ids) / len(ids), 1), **t,
                             five_hit=five["hit"], five_full=five["full"], five_extra=five["extra"],
                             rest_answered=sum(bool(given[q]) for q in others) if others else None,
                             rest_bodies=sum(len(given[q]) for q in others) if others else None))
        out[suite] = rows
        show(f"{suite}: one judge alone on the wide pool, each under its own gap; {len(ids)} labelled and "
             f"{len(rest)} other questions",
             ["judge", "pool", "pairs", "hit", "full", "latest", "extra bodies", "others answered", "their bodies",
              "showing five: hit / full / extra"],
             [[x["judge"], f"{x['dense']}+{x['sparse']}", x["pairs"], x["hit"], x["full"], x["latest"], x["extra"],
               x["rest_answered"], x["rest_bodies"], f"{x['five_hit']} / {x['five_full']} / {x['five_extra']}"]
              for x in rows])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    name = parser.parse_args().name
    table = globals()[name]()
    save(OUT / "tables" / f"{name}.json", table)


if __name__ == "__main__":
    sys.exit(main())
