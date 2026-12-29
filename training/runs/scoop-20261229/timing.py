"""What the deeper look costs on this machine, through the real service and models: python timing.py <items.json> <stores.json> <out.json>
Set up as tools/smoke.sh. One store holds the facts of all the stores. 1: a request of n pairs, by n. 2: from a message's answer to a fact in hand. 3: another session's message, alone and while a look is read (1.2 s after the message it is for)."""
import json, os, statistics, sys, time, urllib.request
os.environ["AGENTS_MEMORY_LEDGER__LIFECYCLE__IDLE_SECONDS"] = "600"  # what is asked of the sidecar alone does not keep the service up
sys.stdout.reconfigure(encoding="utf-8")
import ledger_service as pmb
from agents_memory_ledger import client, config as settings, sidecar
items, stores_, out = json.load(open(sys.argv[1], encoding="utf-8")), json.load(open(sys.argv[2], encoding="utf-8")), {}
some = [m for m in items if not m["given"]][:24]; facts = [f for s in stores_.values() for f in s.values()][:600]; web = urllib.request.build_opener(urllib.request.ProxyHandler({}))
stores = pmb.Stores(); stores.reset(); show = lambda v: f"median {statistics.median(v):.0f}, nine in ten under {sorted(v)[int(.9 * len(v))]:.0f}, most {max(v):.0f} ms"
try:
    service = stores._open("t"); call = lambda path, body, who="pmb": client.call(service, "POST", path, body, instance=who, timeout=60)[1]
    for title, text, words in facts: call("/v1/tools/call", {"tool": "fact_store", "args": dict(action="add", title=title, content=text, keywords=words, origin="said")})
    data = pmb.ROOT / "t"; stores._indexed(data); url = sidecar.address(settings.load(data, {})); health = json.load(web.open(url + "/health", timeout=5)); print(health["facts"], "facts, deeper", health.get("deeper"), health["device"])
    def ask(body): t = time.perf_counter(); r = json.load(web.open(urllib.request.Request(url + "/deeper", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=60)); return r, 1000 * (time.perf_counter() - t)
    recall = lambda m, s: (t := time.perf_counter(), call("/v1/recall", {"prompt": m["text"], "session_id": s, "source": "person"}), 1000 * (time.perf_counter() - t))[1:]
    for n in range(6): recall(some[n], f"warm{n}")
    time.sleep(6); ids = [p[0] for p in ask(dict(query=some[0]["text"], sentences=[], ids=[], k=40, min_trust=.3))[0]["pool"]]
    for size, text in ("short", some[0]["text"][:60]), ("500 characters", (some[1]["text"] * 40)[:500]), ("900", (some[2]["text"] * 80)[:900]):
        for n in (1, 4, 8, 16): v = [ask(dict(read=[[text, ids[k:k + n]]], min_trust=.3))[1] for k in range(5)]; out[f"{size} {n}"] = v; print(f"   {size}, {n} pairs: {show(v)}", flush=True)
    alone = [recall(m, f"alone{n}")[1] for n, m in enumerate(some[:12])]; time.sleep(8); beside, ready, tool = [], [], []
    for n, m in enumerate(some[:12]):
        got, _ = recall(some[(n + 5) % len(some)], f"look{n}"); start = time.perf_counter()
        if got["count"]: continue
        time.sleep(1.2); beside.append(recall(m, f"beside{n}")[1])
        while time.perf_counter() - start < 12:
            t = time.perf_counter(); told = call("/v1/updates", {"session_id": f"look{n}"}); tool.append(1000 * (time.perf_counter() - t))
            if told["fact_ids"]: ready.append(1000 * (time.perf_counter() - start)); break
            if n % 3 and time.perf_counter() - start > 4: break
            time.sleep(.1)
    print("another session's message, alone:", show(alone)); print("   while a look is read:", show(beside)); print("a tool's result:", show(tool)); print("looks that brought a fact after:", [round(x) for x in ready]); out.update(alone=alone, beside=beside, ready=ready, tool=tool); json.dump(out, open(sys.argv[3], "w"))
finally: stores.reset()
