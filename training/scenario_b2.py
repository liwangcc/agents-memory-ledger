"""B2 development policy and batch preparation. Accept only sealed training scenes."""
from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
import math

from scenario_data import schedules
from scenario_keywords import load, require
from scenario_seal import expand
from scenario_select import POLICY, rule
from task_recall import lines, sha
from v4_data import file_sha, row_hashes


def extend(folder, digest, answers, original, old_schedules):
    import train
    dev_keys = set()
    index = defaultdict(lambda: defaultdict(list))
    data = list(original)
    token_rows = {}
    for split in ("train", "dev"):
        pairs = list(expand(folder, digest, split))
        prompts = [train.judge_prompt(q, document) for _, q, document, _ in pairs]
        tokens = answers.tokenizer(prompts, add_special_tokens=False, verbose=False)["input_ids"]
        require(len(tokens) == len(pairs) and max(map(len, tokens)) <= 512, "truncated scene")
        for (key, _, _, y), ids in zip(pairs, tokens, strict=True):
            _, scene, qid, _ = key.split("/")
            require(key not in token_rows, "duplicate scene pair")
            token_rows[key] = ids
            if split == "dev":
                dev_keys.add(scene)
            else:
                index[scene][qid].append(len(data))
            data.append(train.Example(ids, y, "judge", "scenario-v1", key, split == "dev"))
    require(len(index) == 180 and len(dev_keys) == 20 and not dev_keys.intersection(index), "split contamination")
    ordered = []
    for r in manuscript(folder, digest):
        for p in r["pairs"]:
            key = "/".join(["scenario-v1", r["scenario_id"], p["query_id"], p["fact_id"]])
            ordered.append(token_rows[key])
    require(sha(lines(ordered)) == load(folder / "manifest.json")["encoding"]["sha256"], "token mismatch")
    plan, trace = [], []
    train_ids = [i for i, r in enumerate(data) if not r.dev]
    require(len(old_schedules) == 3, "wrong B1 schedule count")
    for prior, (batches, longest) in zip(old_schedules, schedules(old_schedules, index), strict=True):
        require([b for b in batches if b[0] < len(original)] == prior, "changed old batch order")
        require(sorted(i for b in batches for i in b) == train_ids, "wrong scene coverage")
        trace.append(dict(longest_new_segment=longest, steps=len(batches),
                          sizes=dict(Counter(map(len, batches))),
                          batch_id_sha256=sha(lines([[data[i].key for i in b] for b in batches]))))
        plan.append(batches)
    return data, plan, dict(seed=0, batches=trace, encoded_rows_sha256=row_hashes(data), seal=digest)


def manuscript(folder, digest):
    from scenario_data import read_lines
    require(file_sha(folder / "manifest.json") == digest, "seal changed")
    return read_lines(folder / "rows.jsonl", load(folder / "manifest.json")["files"]["rows.jsonl"])


def s_metrics(features, scores):
    """Reapply production one-hop decision on frozen, label-independent candidates."""
    results, total, scenes = {}, Counter(), set()
    require(len(features) == len(scores) and {r["key"] for r in features} == scores.keys(), "wrong dev keys")
    for row in features:
        k = row["key"]
        t = set(row["targets"])
        scene = k.split("/")[0]
        scenes.add(scene)
        docs = row["docs"]
        keys = [d["key"] for d in docs]
        require(len(keys) == len(set(keys)) and set(keys) == scores[k].keys() and k not in results
                and all(math.isfinite(v) for v in scores[k].values()), "wrong or repeated S scores")
        facts = [dict(fact_id=d["key"], rank=d["rank"], cos=d["cos"], strict=scores[k][d["key"]]) for d in docs]
        words = {d["key"] for d in docs if d["words"]}
        allowed = {d["key"] for d in docs if d["addable"]}
        shown, ptr = rule.decide(facts, row["base"], words, row["ask"], .55, 7, allowed.__contains__)
        full, top = set(shown), set(shown[:5])
        results[k] = dict(full=shown, pointers=ptr)
        total.update(rows=1, positive=int(bool(t)), H=int(bool(t & top)), E=int(t <= top and not full - t),
                     W=len(full-t), M=int(len(t) > 1 and t <= top), multi=int(len(t) > 1))
    require(len(scenes) == 20 and total["multi"] >= 20 and total["rows"] >= 80, "incomplete S coverage")
    return dict(total), results


def choose(records, live):
    require([r["epoch"] for r in records] == [1, 2, 3], "missing epoch")
    require(live["multi"] >= 20 and live["rows"] >= 80 and live["W"] >= 0, "invalid S baseline")
    pool = []
    for r in records:
        j, s, loss = r["jdev"], r["sdev"], r["old_loss"]
        require(math.isfinite(loss) and loss >= 0 and j["rows"] == 258 and j["multi"] == 21
                and j["positive"] == 135 and all(s[k] == live[k] for k in ("rows", "positive", "multi")),
                "incomplete or incomparable development scores")
        for m in (j, s):
            require(0 <= m["M"] <= m["multi"] <= m["positive"] <= m["rows"]
                    and 0 <= m["H"] <= m["positive"] and 0 <= m["E"] <= m["rows"] and m["W"] >= 0,
                    "invalid counts")
        score = sum(Fraction(x["E"], x["rows"]) + Fraction(x["M"], x["multi"]) for x in (j, s))/4
        fail = [k for k, condition in (("old_dev_loss", loss > POLICY["old_loss_max"]),
                                      ("J-dev noise", j["W"] > POLICY["wrong_full_max"]),
                                      ("S noise", s["W"] > live["W"])) if condition]
        r.update(score_fraction=str(score), score=float(score), rejected_by=fail)
        if not fail:
            pool.append((score, j["H"], -j["W"], -loss, -r["epoch"]))
    return -max(pool)[-1] if pool else None
