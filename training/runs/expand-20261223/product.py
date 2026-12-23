"""The second round as the product runs it (recall.explicit_expand), on whole stores through the service. Both arms come from one run: what the first round read
gives the wide pool alone, the first and the second what was shown.
    python product.py run <out> <long|locomo> <store,store,...>      LEDGER_PMB_* as in ledger_service.py with SOURCE=explicit WIDE=1 EXPAND=1; PYTHONPATH=src;benchmarks;benchmarks/precisionmembench
    python product.py report <out> <long|locomo> [prefix] [cut]      cut: what cutting each word search at that many facts would have shown"""
import json, os, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; GAP, FLOOR = 3.0, -2.5
TRACE = os.environ.get("EXPAND_TRACE", "")


def serve(args):
    """The service with its second round written down."""
    from agents_memory_ledger import host
    from agents_memory_ledger.__main__ import main
    find = host.import_provider_module

    def found(name):
        module = find(name)
        if name == "semantic.wide_recall" and not hasattr(module, "_traced"):
            module._traced, second = True, module.Provider._second_round

            def traced(self, query, rows, health, deadline):
                start = time.perf_counter(); more = second(self, query, rows, health, deadline)
                with open(TRACE, "a", encoding="utf-8") as f: f.write(json.dumps(dict(first=[[r["fact_id"], r["strict"]] for r in rows], second=[[r["fact_id"], r["strict"]] for r in more], ms=round((time.perf_counter() - start) * 1000), words=len(self._widener._vectors))) + "\n")
                return more
            module.Provider._second_round = traced
        return module
    host.import_provider_module = found; sys.exit(main(args))


def fixture(kind, name):
    if kind == "locomo":
        import locomo_local
        return locomo_local.prepare(json.loads(Path(os.environ["LOCOMO"]).read_bytes())[int(name)])
    d = json.loads((ROOT / f"training/recall/long-20261220/stores/{name}.json").read_text(encoding="utf-8"))
    return dict(facts=[dict(id=t["id"], content=f"{t['date']} {t['speaker']}: {t['text']}"[:499]) for t in d["turns"]], queries=[dict(id=q["id"], text=q["question"], gold=q["evidence"], category=q["type"]) for q in d["questions"]])


def take():
    from agents_memory_ledger import host  # noqa: F401 - sets the engine up
    from agents_memory_ledger.engine.semantic import widen
    return widen.TAKE


def run(out, kind, names):
    import ledger_service as pmb
    assert pmb.SOURCE == "explicit" and os.environ["LEDGER_PMB_WIDE"] == os.environ["LEDGER_PMB_EXPAND"] == "1"
    popen = pmb.subprocess.Popen; pmb.subprocess.Popen = lambda a, **k: popen([a[0], "-B", str(Path(__file__).resolve()), "serve", *a[3:]], **k)
    trace = Path(TRACE); Path(out).mkdir(parents=True, exist_ok=True); stores = pmb.Stores(); stores.reset()
    last = lambda: json.loads(trace.read_text(encoding="utf-8").splitlines()[-1])
    try:
        for name in names.split(","):
            to = Path(out, f"{kind}-{name}.json")
            if to.exists(): continue
            f = fixture(kind, name); start = time.time(); rows = []
            for x in f["facts"]: stores.add(name, x["content"], x["id"])
            stores.wait(); trace.write_text("", encoding="utf-8"); begun, seen = time.time(), -1
            while True:  # the store's words are learned after the first search
                stores.search(name, f["queries"][0]["text"], 5); words = last()["words"]
                if words == seen: break
                seen = words; time.sleep(3)
            learned = time.time() - begun; ids = stores.ids[name]
            for q in f["queries"]:
                trace.write_text("", encoding="utf-8"); t = time.perf_counter(); shown = [r["id"] for r in stores.search(name, q["text"], 5)]; ms = round((time.perf_counter() - t) * 1000)
                got = last() if trace.stat().st_size else None
                rows.append(dict(qid=q["id"], gold=q["gold"], category=q["category"], shown=shown, ms=ms, **({} if got is None else dict(first=[[ids[i], v] for i, v in got["first"]], second=[[ids[i], v] for i, v in got["second"]], second_ms=got["ms"]))))
            to.write_text(json.dumps(dict(take=take(), words=seen, learned=round(learned, 1), rows=rows)), encoding="utf-8", newline="\n"); print(name, len(f["facts"]), "facts", seen, "words, learned in", round(learned), "s | built", round(begun - start), "s, asked", round(time.time() - begun - learned), "s | no trace", sum("first" not in r for r in rows), flush=True)
    finally: stores._stop()


def rule(pairs):
    best = sorted(pairs, key=lambda p: -p[1]); return [i for i, v in best if v >= FLOOR and v >= best[0][1] - GAP][:5]


def report(out, kind, prefix="", cut=""):
    import math
    files = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(out).glob(f"{kind}-{prefix}*.json"))]; rows = [r | dict(take=f.get("take", 10)) for f in files for r in f["rows"]]; lost = sum("first" not in r for r in rows); rows = [r for r in rows if "first" in r]
    print(len(files), "stores", len(rows), "questions,", lost, "without a wide reading | the rule here says what the product showed:", sum(set(rule(r["first"] + r["second"])) == set(r["shown"]) for r in rows))
    most = int(cut or 99); part = lambda r: r["second"][:r["take"]][:most] + r["second"][r["take"]:][:most]  # the keys' ten come first, then the table's that they lack
    arms = dict(alone=lambda r: rule(r["first"]), widened=lambda r: rule(r["first"] + part(r))); asked = [r for r in rows if r["gold"]]; none = [r for r in rows if not r["gold"]]
    for name, of in arms.items(): print(f"{name:8s} hit {sum(bool(set(r['gold']) & set(of(r))) for r in asked)}/{len(asked)}, all of it {sum(set(r['gold']) <= set(of(r)) for r in asked)}, others shown {sum(len(set(of(r)) - set(r['gold'])) for r in asked)} | no answer: {sum(len(of(r)) for r in none)} shown on {len(none)}, nothing shown {sum(not of(r) for r in none)}")
    hit = lambda r, of: bool(set(r["gold"]) & set(of(r))); win = sum(hit(r, arms["widened"]) and not hit(r, arms["alone"]) for r in asked); loss = sum(hit(r, arms["alone"]) and not hit(r, arms["widened"]) for r in asked); n = win + loss
    reach = lambda k: sum(bool(set(r["gold"]) & {i for i, _ in (r["first"] + part(r) if k else r["first"])}) for r in asked); ms = sorted(r["ms"] for r in rows); two = sorted(r["second_ms"] for r in rows); at = lambda v, p: v[int(p * (len(v) - 1))]
    print(f"gained {win}, lost {loss}, p {min(1, 2 * sum(math.comb(n, i) for i in range(min(win, loss) + 1)) / 2 ** n):.4f} | evidence read {reach(0)} -> {reach(1)} | read {sum(len(r['first']) for r in rows) / len(rows):.1f} + {sum(len(part(r)) for r in rows) / len(rows):.1f}, second round failed or empty {sum(not r['second'] for r in rows)}")
    print(f"ms p50 {at(ms, .5)} p95 {at(ms, .95)} max {ms[-1]}, of them the second round p50 {at(two, .5)} p95 {at(two, .95)}, over 3 s {sum(m > 3000 for m in ms)} | words learned", [(f["words"], f["learned"]) for f in files])


if __name__ == "__main__": serve(sys.argv[2:]) if sys.argv[1] == "serve" else dict(run=run, report=report)[sys.argv[1]](*sys.argv[2:])
