"""The pairs to train on: what the product had the judge read for each new message, old pairs beside them, and the long ones by themselves.
    python mix_hard.py <plan.json> <out folder>        a Python with transformers for the lengths; no card
plan.json: {"root", "sets": [[sets.json, set, [records], [banks], long], ...], "long": [[sets.json, set, [banks]], ...], "old": old-train.json, "out": [ids of messages left out], "old_share": .3, "close": {"whole": 3, ...}, "beside": 4, "alone": 1, "even": 3, "hush": .545}
Writes short.jsonl (questions whose pairs all have at most 512 tokens) long.jsonl (the others, to 2,048, and all of the long sets) and all.jsonl, each a pair a line: q, doc, y, ask (the question it belongs to: its facts are read together), group, new, channel, set.

A set's pairs are those of push-context-20261224/build.py: a reading of the message alone is to be given what it needs by itself, one behind the agent's reply what it needs then.
Two things are new. A fact that can only be found through another (R-W3's "chain": the message asks for a job, A names the machine, B is the machine's own rule) is not taught as if the
message alone called for it (labeling-standard-addendum-20261218.md): it stands behind what was already recalled, in the words of judged_recall.two_hop_query, beside the facts that stay out
even then. And what R-W1 labelled "said" under the ruling before 2026-12-26 is left out whole.
A long pair has the whole message, or the whole talk so far and then the message.
Old pairs: a question of the shipped adapter's own training with as many facts not to be given for each to give as the new pairs have in all, the ones sharing most characters with it; drawn by
the question's hash till they are old_share of the whole. The five limits of recall/shortcuts.py must hold for each file, or nothing is to be trained on."""
import hashlib, json, os, sys, tempfile
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "push-context-20261224", HERE.parents[1] / "recall", *(Path(x) for x in filter(None, os.environ.get("ALSO", "").split(os.pathsep)))): sys.path.insert(0, str(p))
import shortcuts

HOP = "{q}\n[Already recalled]\n- {fact}"  # judged_recall.two_hop_query, for one fact
MOST, LONGEST, ROOM = 512, 2048, 900  # tokens of a short and of a long pair; characters of a second hop's question


def hashed(x): return int(hashlib.sha256(x.encode()).hexdigest(), 16)
def doc(fact):
    """managed_server.judge_doc of the fact as the store keeps it: its title first among the keywords. Left out till 2026-12-27: the three recipes were taught facts without titles."""
    title, text, keywords = fact; some = [title] * bool(title) + [k for k in keywords if k.casefold() != title.casefold()]; return f"{text}\nKeywords: {', '.join(some)}" if some else text
def tag(sets, m): return m["group"].rsplit("-", 1)[-1] if "-talk-" not in m["group"] and "-long-" not in m["group"] else m["group"]


def taught(m):
    """Its labels as they are taught: where only one of writer and labeller saw it in the message alone, it is to be given behind the reply and is no lesson for the message alone."""
    assert "chain" in m or m.get("skip"), "sets made before 2026-12-26: play.py sets"; return {f: "ctx" if f in m["doubt"] else v for f, v in m["labels"].items()}


def of_set(name, stores, reads, banks, long, left_out):
    import build
    out = []
    for s in stores:
        if s["store"][-2:] not in banks: continue
        for m in s["messages"]:
            if m.get("skip") or m["id"] in left_out or m["id"] not in reads: continue
            m = dict(m, labels=taught(m)); chain = m["chain"]; second = set(chain[1:]); have = []
            for c, text, f, y in build.rows(m, reads[m["id"]]["reads"], s["facts"], long):
                if f in second and y: continue
                have.append((c, text, f, y))
            if chain and m["labels"].get(chain[0]) in ("yes", "ctx"):
                before = f"{m['before']}\n" if m["labels"][chain[0]] == "ctx" and m["before"] else ""; q = HOP.format(q=before + m["text"], fact=" ".join(s["facts"][chain[0]][1].split()))[:ROOM]
                near = [r[2] for r in sorted((r for r in reads[m["id"]]["reads"] if r[0] == "whole"), key=lambda r: r[3])]; no = [f for f in dict.fromkeys([*(f for f, v in m["labels"].items() if v == "no" and f in m["own"]), *near]) if m["labels"].get(f) == "no"][:4]
                have += [("hop", q, f, 1) for f in second if m["labels"].get(f) in ("yes", "ctx")] + [("hop", q, f, 0) for f in no]
            out += [dict(q=t, doc=doc(s["facts"][f]), y=y, group=f"{s['store']}/{tag(None, m)}", ask=f"{name}|{m['id']}|{hashlib.sha256(t.encode()).hexdigest()[:12]}", channel=c, set=name, id=m["id"], fact=f, new=True) for c, t, f, y in have]
    return out


def of_long(name, stores, banks, left_out):
    """A long message or a talk so far, with every fact a labeller looked at: what is needed, and up to four of the rest for each (six where nothing is needed), the writer's own near misses first."""
    out = []
    for s in stores:
        if s["store"][-2:] not in banks: continue
        said = defaultdict(list)
        for m in s["messages"]:
            talk = said[m.get("session") or m["id"]]; q = "\n".join([*talk, m["text"]])
            if not m.get("skip") and m["id"] not in left_out and m["labels"]:
                yes = [f for f, v in m["labels"].items() if v in ("yes", "ctx") and f not in m["chain"][1:]]; no = sorted((f for f, v in m["labels"].items() if v == "no"), key=lambda f: (f not in m["own"], hashed(m["id"] + f)))[:max(6, 4 * len(yes))]
                out += [dict(q=q, doc=doc(s["facts"][f]), y=y, group=f"{s['store']}/{m['group']}", ask=f"{name}|{m['id']}", channel="long", set=name, id=m["id"], fact=f, new=True) for y, some in ((1, yes), (0, no)) for f in some]
            if m.get("reply") is not None: talk += [m["text"], m["reply"]]
    return out


def chosen(rows, beside, alone):
    """Of what a question was read with and is not to be given, the facts that share most characters with it: *beside* for each to give, *alone* where nothing is. By closeness, the counting of
    common characters told .76 of the new pairs; and with as many for an empty question as for another, its wording told which it was."""
    asks, out = defaultdict(list), []
    for r in rows: asks[r["ask"]].append(r)
    for some in asks.values():
        yes = [r for r in some if r["y"]]; no = sorted((r for r in some if not r["y"]), key=lambda r: (-shortcuts.shared(r["q"], r["doc"]), r["doc"])); out += yes + no[:beside * len(yes) if yes else alone]
    return out


def even(rows, each):
    """No reading of a set tells by itself that something is to be given: where a set's channel has fewer than *each* not to be given for one that is, questions with facts to give alone go first, then
    those with the most to give, by their hash, till it has. Of a long message's sentences half were to be given, of all other readings one in five."""
    by = defaultdict(lambda: defaultdict(list)); out = []
    for r in rows: by[r["set"], r["channel"]][r["ask"]].append(r)
    for (name, channel), asks in by.items():
        yes, no = (sum(r["y"] == y for some in asks.values() for r in some) for y in (1, 0))
        for ask in sorted(asks, key=lambda a: (-sum(r["y"] for r in asks[a]) / len(asks[a]), hashed(a))):
            if no >= each * yes: break
            y = sum(r["y"] for r in asks[ask])
            if len(asks[ask]) - y >= each * y: break  # what is left has what it needs
            yes -= y; no -= len(asks[ask]) - y; asks[ask] = []
        out += [r for some in asks.values() for r in some]
    return out


def hushed(rows, limit):
    """Without the empty questions whose wording gives them away most (small talk, a word of assent), a twentieth of them at a time, till the wording of the questions tells no more than *limit*.
    Nothing that is to be given goes."""
    while True:
        told = shortcuts.wording(rows, "q"); now = shortcuts.auc(told, [r["y"] for r in rows]); some, full = defaultdict(list), {r["ask"] for r in rows if r["y"]}
        if now <= limit: return rows, now
        for r, v in zip(rows, told):
            if r["ask"] not in full: some[r["ask"]].append(v)
        gone = set(sorted(some, key=lambda a: sum(some[a]) / len(some[a]))[:max(20, len(some) // 20)]); rows = [r for r in rows if r["ask"] not in gone]


def old_pairs(path, each, most):
    """Old questions of every source in equal shares as far as it has them, with what they have not to be given, up to *each* for one that is; questions with nothing to give make up what is short of that.
    (Only questions with *each* or more would do, as mix.py has it, leaves one source of three.)"""
    asked = defaultdict(lambda: ([], []))
    for r in json.loads(Path(path).read_text(encoding="utf-8")):
        if not r["key"].startswith("new-20261218/"): asked[("lib" if r["key"].startswith("lib") else r["key"].split("/")[0]), r["q"]][r["y"]].append(r["doc"])
    by = defaultdict(list); [by[src, bool(yes)].append((q, no, yes)) for (src, q), (no, yes) in sorted(asked.items(), key=lambda x: hashed(x[0][1])) if no or yes]
    out, sources = [], sorted({s for s, _ in by}); short = {s: 0 for s in sources}
    while len(out) < most and any(by.values()):
        for s in sources:
            if by[s, True] and short[s] < each * 4: q, no, yes = by[s, True].pop(0)
            elif by[s, False]: q, no, yes = by[s, False].pop(0)
            elif by[s, True]: q, no, yes = by[s, True].pop(0)
            else: continue
            no = sorted(no, key=lambda d: (-shortcuts.shared(q, d), d))[:each * max(1, len(yes))]; short[s] += each * len(yes) - len(no)
            out += [dict(q=q, doc=d, y=y, group=f"old/{q}", ask=f"old|{s}|{q}", new=False, channel="old", set="old", source=s) for y, some in ((0, no), (1, yes)) for d in some]
    return out


def tell(name, rows):
    if not rows: print(name, "nothing"); return False
    g = shortcuts.gauge(rows); g["fact alone"] = shortcuts.gauge([dict(r, group=r["doc"]) for r in rows])["fact alone"]; fine = all(v["ok"] for v in g.values())
    print(f"{name}: {len(rows)} pairs, {sum(r['y'] for r in rows)} to give |", {k: (v["auc"], "ok" if v["ok"] else "OUT") for k, v in g.items()}); return fine


def main(plan, out):
    plan = json.loads(Path(plan).read_text(encoding="utf-8")); root = Path(plan["root"]); left_out = set(plan["out"]); os.environ["CLOSE"] = ",".join(f"{k}={v}" for k, v in plan.get("close", {}).items()); Path(out).mkdir(parents=True, exist_ok=True)
    from replay import load
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(plan["tokenizer"]); new, long = [], []
    for path, name, records, banks, is_long in plan["sets"]:
        stores = json.loads((root / path).read_text(encoding="utf-8"))[name]; reads = {}
        for r in records: reads.update({i: x for i, x in load(str(root / r)).items() if not x["degraded"]})
        some = of_set(name, stores, reads, set(banks), 4 if is_long else 0, left_out); new += some; c = Counter((r["channel"], r["y"]) for r in some); print(f"{name:9s}", len({r['id'] for r in some}), "messages", len(some), "pairs", {k: (c[k, 1], c[k, 0]) for k in dict.fromkeys(k for k, _ in c)}, flush=True)
    for path, name, banks in plan.get("long", []): some = of_long(name, json.loads((root / path).read_text(encoding="utf-8"))[name], set(banks), left_out); long += some; print(f"{name:9s} long:", len({r['id'] for r in some}), "messages", len(some), "pairs", sum(r["y"] for r in some), "to give")
    if plan.get("beside"): new, long = (chosen(x, plan["beside"], plan["alone"]) for x in (new, long))
    if plan.get("even"): was = Counter((r["set"], r["channel"], r["y"]) for r in new); new = even(new, plan["even"]); now = Counter((r["set"], r["channel"], r["y"]) for r in new); print("evened out:", {f"{s} {c}": f"{was[s, c, 1]}/{was[s, c, 0]} -> {now[s, c, 1]}/{now[s, c, 0]}" for s, c in dict.fromkeys((s, c) for s, c, _ in was) if now[s, c, 1] != was[s, c, 1]})
    each = round(sum(1 - r["y"] for r in new) / max(1, sum(r["y"] for r in new))); old = old_pairs(plan["old"], each, int(len(new) * plan["old_share"] / (1 - plan["old_share"]))); every = new + old
    size = lambda r: len(tok.encode(f"{r['q']}\n{r['doc']}", add_special_tokens=False).ids) + 140  # the frame and the instruction
    for r in every + long: r["tokens"] = size(r)
    longest = defaultdict(int)  # a question goes whole: cut pair by pair, one in ten long messages was left with one kind of fact alone
    for r in every + long: longest[r["ask"]] = max(longest[r["ask"]], r["tokens"])
    short = [r for r in every if longest[r["ask"]] <= MOST]; far = [r for r in every if MOST < longest[r["ask"]] <= LONGEST] + [r for r in long if longest[r["ask"]] <= LONGEST]; cut = sum(longest[r["ask"]] > LONGEST for r in every + long)
    if plan.get("hush"): n = len(short); short, now = hushed(short, plan["hush"]); print("empty questions told by their wording left out:", n - len(short), "pairs of", n, "| the wording of a question now tells", round(now, 3))
    print("old pairs by source", dict(Counter((r["source"], r["y"]) for r in old)), "|", cut, "pairs of questions over", LONGEST, "tokens left out |", each, "not to be given for one that is")
    for name, rows in (("short", short), ("long", far), ("all", short + far)):
        (Path(out) / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n"); fine = tell(name, rows); sizes = sorted(r["tokens"] for r in rows)
        if rows: print("   tokens, median 90% most", sizes[len(sizes) // 2], sizes[len(sizes) * 9 // 10], sizes[-1], "|", "fine" if fine else "NOT TO BE TRAINED ON", "| new", sum(r["new"] for r in rows), "| sha256", hashlib.sha256((Path(out) / f"{name}.jsonl").read_bytes()).hexdigest())
        for part in ("new", "old"): tell(f"   {part}", [r for r in rows if r["new"] == (part == "new")])


if __name__ == "__main__": main(*sys.argv[1:])
