"""The bar of a fact found by its name, for a weight and its limits (C5): python names_bar.py <e0|mlp-e2|name> <rule.json> <readings.json> [look]
Replay: what the version gives on the pick half, and then up to four facts of named-pairs.jsonl that it does not give yet, each with its passage's reading: given from the bar on, never counted as the closest, and only if the names fit or the reading is sure.
A pair that is the whole message or a sentence read already is no different here: it is given or not by its own bar first."""
import os, sys
name, rule_, readings, *look = sys.argv[1:]; sys.argv = sys.argv[:1]
assert look in ([], ["look"]), look
import math, numpy as np, pick2, grid; from common import *; from retune import quick, ready
rule = {**grid.START, **json.load(open(rule_))}; rule["far"] = tuple(rule["far"]); pairs = jl(N / "named-pairs.jsonl"); got = {int(k): v for k, v in json.load(open(readings)).items()}; kn = pick2.knots_of(name) if name != "e0" else None
h = pick2.Half(name, "look" if look else "pick"); score = judged(); found = collections.defaultdict(list)
for i, p in enumerate(pairs): s = put(kn, got[i]) if kn else got[i]; found[p["set"], p["id"]].append((p["fact"], s, p["words"], p["fits"], p["df"]))
o = ready(rule); packs = h.packs(rule); w = rule.get("words", .5578); base = [h.short.get(i, quick(packs[i], o)) for i in range(len(h.rows))]; bare_ = collections.Counter()
z = lambda s, words: 1 / (1 + math.exp(-(.5502 * (s - rule["less"]) + w * words - 2.1772)))
print(name, "messages with a fact found by a name:", sum(k in found for k in h.keys), "| given without names:", sum(map(len, base)))
want = {}
short = {**grid.START, **json.load(open(N / ("rule-main.json" if name == "e0" else "rule-registered.json")))}; whole = rule
for part in (("short", "longer") if pick2.LINE else ("all",)):
  rule = short if part == "short" else whole; w = rule.get("words", .5578); print("  ", part)
  for bar in (.10, .15, .20, .25, .30, .35, .40, .45, .50, .60, .70):
      d = np.zeros((len(h.rows), 3)); more = 0; unjudged = 0
      for i, k in enumerate(h.keys):
          if part != 'all' and (i in h.short) != (part == 'short'): continue
          some = [x for x in found.get(k, ()) if x[0] not in base[i]][:int(os.environ.get("MOST", 4))]; new = sorted(((z(s, words), f) for f, s, words, fits, _ in some if z(s, words) >= bar and (fits or s - rule["less"] >= rule["sure"])), reverse=True)[:max(0, 7 - len(base[i]))]
          v = h.rows[i][1]; r0 = sum(v.get(f, 0) > 0 for f in base[i])
          for _, f in new:
              more += 1; x = v.get(f)
              if x is None: unjudged += 1; want.setdefault("|".join(k), set()).add(f)
              elif x > 0: d[i, 0] += 1
              elif x < 0: d[i, 1] += 1
          d[i, 2] = int(r0 + d[i, 0] > 0) - int(r0 > 0)
      n = d[:, 0] - d[:, 1]; f = lambda y: "(%+d..%+d)" % h.span(y); print(f"   from {bar:.2f}: {more:3d} facts more, right {d[:, 0].sum():+.0f} {f(d[:, 0])}, wrong {d[:, 1].sum():+.0f} {f(d[:, 1])}, net {n.sum():+.0f} {f(n)}, messages {d[:, 2].sum():+.0f}, judged by nobody {unjudged}")
if not look: old = json.load(open("named-want.json")) if Path("named-want.json").exists() else {}; json.dump({k: sorted({*old.get(k, []), *want.get(k, ())}) for k in {*old, *want}}, open("named-want.json", "w"))
