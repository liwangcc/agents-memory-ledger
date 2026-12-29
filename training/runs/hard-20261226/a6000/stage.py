"""Gathers from a run's folder what pack.sh wants, with paths that know nothing of the machine: python stage.py <run folder> <out>
<run folder> holds fit/mix-t.35, fit/mix-a6000, fit/probe-long (with "base" and "was"), fit/scale-pairs.jsonl, fit/probe-dev.jsonl, sets/ and rec/{e0,hard}."""
import json, shutil, sys
from pathlib import Path

NEW = dict(D1=("sets-old", "D1", ["e0/D1"], "010203 040506"), W1=("sets-old", "W1", ["e0/W1-real"], "06 0708"), W2=("sets-old", "W2", ["e0/W2-real"], "06 0708"), W1l=("sets-old", "W1-long", ["e0/W1l"], "06 0708"),
           W2l=("sets-old", "W2-long", ["e0/W2l"], "06 0708"), W3=("sets-hard", "W3", ["hard/W3-0", "hard/W3-1"], "2728 2930"), D2=("sets-d2", "D2", ["hard/D2"], "0102 0304"))  # which banks pick and which are looked at once: PICK.md
OLD = dict(old=["old"], gpt=["gpt"], dated=["dated-0", "dated-1"], one=["one-0"], alone=["alone-0", "alone-1"], chat=["chat"])


def main(run, out):
    run, out = Path(run), Path(out); [(out / d).mkdir(parents=True, exist_ok=True) for d in ("fit", "sets", "rec/e0")]
    for new, old in (("short", "mix-t.35/short-was"), ("long", "mix-a6000/long-was"), ("probe-long", "probe-long/long-was"), ("scale-pairs", "scale-pairs"), ("probe-dev", "probe-dev")): shutil.copyfile(run / f"fit/{old}.jsonl", out / f"fit/{new}.jsonl")
    a, b = ([json.loads(l) for l in p.open(encoding="utf-8")] for p in (run / "fit/mix-a6000/short.jsonl", out / "fit/short.jsonl"))
    assert [(r["q"], r["doc"], r["y"]) for r in a] == [(r["q"], r["doc"], r["y"]) for r in b], "the short pairs of the two mixes are not the same"
    for f in ("short", "long"): assert all("base" in r and "was" in r for r in map(json.loads, (out / f"fit/{f}.jsonl").open(encoding="utf-8"))), f
    held = {f: json.loads((run / f"sets/{f}.json").read_text(encoding="utf-8")) for f in ("sets-old", "sets-hard", "sets-d2", "unrelated")}; sets, plan, reads = {}, {}, []
    for key, (f, name, recs, banks) in NEW.items():
        pick, look = ([b[i:i + 2] for i in range(0, len(b), 2)] for b in banks.split()); sets[name] = [s for s in held[f][name] if s["store"][-2:] in pick + look]; used = {s["store"] for s in sets[name]}
        for r in recs:
            kept = [l for l in (run / f"rec/{r}.jsonl").open(encoding="utf-8") if json.loads(l)["store"] in used]; (out / f"rec/e0/{r.split('/')[1]}.jsonl").write_text("".join(kept), encoding="utf-8", newline="\n"); reads.append(f"{name}=rec/e0/{r.split('/')[1]}.jsonl")
        plan[key] = dict(kind="new", path="sets/pick.json", name=name, records=[r.split("/")[1] for r in recs], pick=pick, look=look)
    for key, recs in OLD.items():
        sets[key] = held["unrelated"][key]; plan[key] = dict(kind="old", path="sets/pick.json", name=key, records=recs)
        for r in recs: shutil.copyfile(run / f"rec/e0/{r}.jsonl", out / f"rec/e0/{r}.jsonl"); reads.append(f"{key}=rec/e0/{r}.jsonl")
    dump = lambda p, x, **k: (out / p).write_text(json.dumps(x, ensure_ascii=False, **k), encoding="utf-8", newline="\n")
    dump("sets/pick.json", sets); dump("plan.json", dict(root="rec", sets=plan), indent=1); (out / "reads.txt").write_text("sets/pick.json " + " ".join(reads) + "\n", encoding="utf-8", newline="\n")
    print({k: sum(len(s["messages"]) for s in v) for k, v in sets.items()}, len(a), "short pairs")


if __name__ == "__main__": main(*sys.argv[1:])
