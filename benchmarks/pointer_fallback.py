"""Experimental, append-only pointer policy. No training data or labels at decision time."""
from __future__ import annotations

import math

STRICT = -4.0
COS = 0.50
GAP = 0.05


def finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def top_two(rule, facts, base, words, addable):
    """Match decide's stable ordering of scored candidates before its full-text threshold."""
    scored = (f for f in facts if finite(f.get("strict")))

    def probability(f):
        return rule.probability(f["strict"], f["fact_id"] in words, f.get("rank") == 0)

    top = []
    for f in sorted(scored, key=probability, reverse=True):
        if f["fact_id"] in base or addable(f["fact_id"]):
            top.append(f)
            if len(top) == 2:
                break
    return top


def eligible(rule, f, addable):
    return (type(f.get("rank")) is int and f["rank"] >= 0 and finite(f.get("cos"))
            and rule.POINTER_COS <= f["cos"] <= 1 and finite(f.get("strict")) and addable(f["fact_id"]))


def supplement(rule, facts, base, words, ask, addable, full, pointers, *, floor=STRICT, gap=GAP, cos=COS):
    """Return branch name and extra IDs only. Original pointers have priority."""
    room = rule.POINTERS - len(pointers)
    if not ask or room <= 0:
        return None, []
    near = {f["rank"]: f for f in facts if type(f.get("rank")) is int and f["rank"] in (0, 1)}
    if len(near) != 2 or len({f["fact_id"] for f in facts}) != len(facts):
        return None, []
    if sum(f.get("rank") in (0, 1) for f in facts) != 2:
        return None, []
    first, second = near[0], near[1]
    if not (eligible(rule, first, addable) and first["cos"] >= cos and first["strict"] >= floor
            and finite(second.get("cos")) and -1 <= second["cos"] <= first["cos"]
            and finite(second.get("strict"))):
        return None, []
    delta = first["cos"] - second["cos"]
    if second["cos"] >= cos:
        if not (delta <= gap and second["strict"] >= floor and eligible(rule, second, addable)
                and {first["fact_id"], second["fact_id"]} <= words):
            return None, []
        top = top_two(rule, facts, base, words, addable)
        if {f.get("rank") for f in top} != {0, 1}:
            return None, []
        extra = [f["fact_id"] for f in top if f["fact_id"] not in full + pointers]
        return "pair", extra[:room]
    if full or pointers or delta < gap:
        return None, []
    if any(finite(f.get("strict")) and f["strict"] >= first["strict"] for f in facts if f is not first):
        return None, []
    if top_two(rule, facts, base, words, addable)[0] is first:
        return "solo", [first["fact_id"]]
    return None, []
