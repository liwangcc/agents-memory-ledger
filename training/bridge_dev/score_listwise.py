"""Offline scoring and exploratory merging of the one saved response. No network."""
from collections import Counter, defaultdict
import json
import re
from listwise_probe import OUT, MODEL, prepare, require, digest, pinned, PIN


def limit(items, sizes):
    out = []
    for k in dict.fromkeys(items):
        if len(out) == 5 or sum(sizes[v] for v in out) + sizes[k] > 128:
            break
        out.append(k)
    return out


def decode(line, j, options):
    match = re.fullmatch(r"(\d{3}) (-|[A-Z]{1,5})", line)
    require(match and int(match[1]) == j, "bad response index")
    chars = match[2].replace("-", "")
    require(len(set(chars)) == len(chars) and set(chars) <= options.keys(), "bad selections")
    return [options[a] for a in chars]


def update(c, q, chosen, base, sizes):
    refs, selected, previous = set(q["refs"]), set(chosen), set(base)
    found, old = refs & selected, refs & previous
    full, was_full = bool(refs) and refs <= selected, bool(refs) and refs <= previous
    tokens = sum(sizes[k] for k in chosen)
    c.update(n=1, positive=int(bool(refs)), hit=int(bool(found)), full=int(full),
             gain_full=int(full and not was_full), lost_full=int(not full and was_full),
             leaf=int(bool(refs) and q["refs"][-1] in selected), found=len(found),
             gained_refs=len(found-old), lost_refs=len(old-found), extra=len(selected-refs),
             fp=int(not refs and bool(selected)), new_fp=int(not refs and bool(selected) and not previous),
             fixed_fp=int(not refs and not selected and bool(previous)),
             empty_tokens=tokens if not refs else 0, tokens=tokens, bodies=len(selected))
    if q["kind"] == "update":
        before, after = q["refs"]
        c.update(latest=int(after in selected), old_first=int(full and chosen.index(before)<chosen.index(after)))


def score():
    jobs, raw = prepare()
    req = json.loads((OUT/"request.json").read_bytes())
    require(req["sha256"] == digest(raw), "request mismatch")
    response = (OUT/"response.json").read_bytes()
    obj = json.loads(response)
    require(obj["model"] == MODEL and obj["finish"] == "stop", "bad model response")
    manifest = pinned("summary.json", PIN)
    from stories import build, STORIES
    native = {}
    for i in range(len(STORIES)):
        filename = f"{i}-T.json"
        rows = pinned(filename, manifest["receipts"][filename])["rows"]
        for question, row in zip(build(i)[1], rows, strict=True):
            native[question["q"]] = row["native"]
    require(len(native) == len(jobs) == 108, "unexpected questions")
    stats = defaultdict(lambda: defaultdict(Counter))
    available, reviewed = Counter(), Counter()
    for j, (line, job) in enumerate(zip(obj["content"].strip().splitlines(), jobs, strict=True), 1):
        _, opts, q, sizes, base = job
        picks = decode(line, j, opts)
        local = native[q["q"]]
        refs = set(q["refs"])
        pool = set(opts.values())
        available.update(found=len(refs & pool), full=int(bool(refs) and refs <= pool))
        if base and not local:
            reviewed.update(n=1, positive=int(bool(refs)), empty=int(not refs), blocked=int(not picks))
        arms = dict(T=base, model=picks, native_plus=local+picks,
                    gated_native=local+picks if picks else [], gate_only=base if picks else [],
                    weak_only=base if local or picks else [],
                    agree_union=base+picks if base and picks else [],
                    union=base+picks if picks else [])
        for arm, items in arms.items():
            chosen = limit(items, sizes)
            require(set(chosen) <= pool, "outside pool")
            for kind in ("total", q["kind"]):
                update(stats[arm][kind], q, chosen, base, sizes)
    prior = manifest["summary"]["T"]["modes"]["full"]
    require(all(stats["T"]["total"][k] == prior[k] for k in
                ("hit","full","extra","fp","found","tokens","leaf","latest","empty_tokens")), "baseline drift")
    return dict(response_sha256=digest(response), pool=available, weak_review=reviewed, arms=stats)


if __name__ == "__main__":
    result = score()
    target = OUT/"paired.json"
    if target.exists():
        require(json.loads(target.read_bytes()) == result, "summary mismatch")
    else:
        with target.open("x", encoding="utf8") as out:
            json.dump(result, out, indent=2)
    print(result["pool"])
    for name, values in result["arms"].items():
        print(name, dict(values["total"]))
        print({k: (v["full"], v["lost_full"], v["gain_full"]) for k,v in values.items() if k!="total"})
