"""What Ledger's push shows on LoCoMo as it is installed today: the PrecisionMemBench wrapper's own way in (source person, a service on a store of its own, an error when a recall is degraded).
    python push_locomo.py <locomo10.json>      with the LEDGER_PMB_* settings of ledger_service.py; PYTHONPATH=src;benchmarks;benchmarks/precisionmembench. Done conversations are kept"""
import json, sys, time
from pathlib import Path
import locomo_local, ledger_service as pmb
HERE = Path(__file__).resolve().parent; assert pmb.SOURCE == "person" and pmb.MODE == "ledger-2b-int8"
stores = pmb.Stores(); stores.reset()
try:
    for i, sample in enumerate(json.loads(Path(sys.argv[1]).read_bytes())):
        out = HERE / f"locomo-dated-{i}-push-int8-now.json"
        if out.exists(): continue
        fixture = locomo_local.prepare(sample); start = time.time(); rows = []
        for f in fixture["facts"]: stores.add(f"c{i}", f["content"], f["id"])
        stores.wait(); built = time.time() - start
        for q in fixture["queries"]:
            t = time.perf_counter(); shown = [r["id"] for r in stores.search(f"c{i}", q["text"], 5)]
            rows.append(dict(qid=q["id"], shown=shown, ms=round((time.perf_counter() - t) * 1000, 1), gold=q["gold"], category=q["category"]))
        out.write_text(json.dumps(dict(mode="push-int8-now", index=i, rows=rows)), encoding="utf-8", newline="\n")
        asked = [r for r in rows if r["gold"]]; print(i, f"{sum(bool(set(r['gold']) & set(r['shown'])) for r in asked)}/{len(asked)} hit, built {built:.0f} s, asked {time.time() - start - built:.0f} s", flush=True)
finally: stores._stop()
print("finished", flush=True)
