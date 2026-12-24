"""How long whole recalls take through the service on this machine, and what they give: one run for each source tree, then compared.
    python latency.py run <sets.json or push-sets.json> <set:store> <questions> <out.json>
    python latency.py compare <before.json> <after.json>
The service is the one of benchmarks/precisionmembench/ledger_service.py, its environment too: LEDGER_PMB_SOURCE=person times what is pushed
before a turn, explicit with LEDGER_PMB_WIDE=1 (LEDGER_PMB_EXPAND=1) a search. The source tree is the one on PYTHONPATH."""
import json, statistics, sys, time
from pathlib import Path


def run(sets, which, count, out):
    import ledger_service as pmb
    name, store = which.split(":"); store = next(s for s in json.loads(Path(sets).read_text(encoding="utf-8"))[name] if s["store"] == store); stores = pmb.Stores(); stores.reset(); rows = []
    asked = [(m[0], m[1], m[2]) for m in store["messages"]] if "messages" in store else [(q["key"], "search", q["q"]) for q in store["questions"]]
    kinds = {}
    for a in asked: kinds.setdefault("alone" if a[1] == "clean" else "search" if a[1] == "search" else "long", []).append(a)
    each = int(count) // len(kinds); asked = [(k, *a) for k, some in kinds.items() for a in some[::max(1, len(some) // each)][:each]]
    try:
        start = time.time()
        for f, text in store["facts"].items(): stores.add(store["store"], text if isinstance(text, str) else text[1], f)
        stores.wait(); print(len(store["facts"]), "facts in", round(time.time() - start), "s", flush=True)
        for _, _, _, text in asked[:3]: stores.search(store["store"], text, 5)
        if pmb.os.environ.get("LEDGER_PMB_EXPAND") == "1": time.sleep(25)  # it learns the store's words after the first search
        for kind, ident, _, text in asked:
            t = time.perf_counter(); shown = [r["id"] for r in stores.search(store["store"], text, 9)]; rows.append(dict(id=ident, kind=kind, chars=len(text), ms=round((time.perf_counter() - t) * 1000), shown=shown))
    finally: stores._stop()
    Path(out).write_text(json.dumps(rows), encoding="utf-8"); tell(out, rows)


def tell(title, rows):
    for k in dict.fromkeys(r["kind"] for r in rows):
        ms = sorted(r["ms"] for r in rows if r["kind"] == k); print(f"{title} {k}: {len(ms)} recalls, p50 {statistics.median(ms):.0f} p95 {ms[int(.95 * (len(ms) - 1))]} max {ms[-1]} ms", flush=True)


def compare(before, after):
    a, b = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (before, after)); assert [r["id"] for r in a] == [r["id"] for r in b]; tell(before, a); tell(after, b)
    for k in dict.fromkeys(r["kind"] for r in a):
        x, y = ([r for r in some if r["kind"] == k] for some in (a, b)); ratio = sorted(q["ms"] / p["ms"] for p, q in zip(x, y))
        print(f"{k}: the same facts for {sum(set(p['shown']) == set(q['shown']) for p, q in zip(x, y))} of {len(x)}, median of the ratios {statistics.median(ratio):.2f}; facts given {sum(len(p['shown']) for p in x)} -> {sum(len(q['shown']) for q in y)}")


if __name__ == "__main__": dict(run=run, compare=compare)[sys.argv[1]](*sys.argv[2:])
