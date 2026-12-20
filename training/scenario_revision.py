"""Whole-scene replacement and cross-review, retaining only proven unchanged receipts.

Use the original scenario_data and scenario_seal formats for every full snapshot.
All paths are relative to the experiment directory. Each output is created once.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import json
import random

import scenario_data as sd
from scenario_keywords import SPEC, require, load, put, save
from task_recall import lines, sha
from v4_data import file_sha


def verified(path, expected):
    require(file_sha(path) == expected, f"changed {path.name}")
    return load(path)


def named(path):
    return [path.resolve().relative_to(SPEC.resolve()).as_posix(), file_sha(path)]


def pair(ref):
    name, digest = ref
    path = (SPEC / name).resolve()
    require(path.is_relative_to(SPEC.resolve()) and file_sha(path) == digest, f"changed {name}")
    return path, digest


def read(ref):
    return list(sd.read_lines(*pair(ref)))


def other(name):
    key, = set(sd.WRITERS) - {name}
    return key


def inventory(state):
    sources = {k: pair(state["authors"][k]) for k in sd.WRITERS}
    reviews = {k: pair(state["reviews"][k]) for k in sd.WRITERS}
    audit, digest = pair(state["audit"])
    root = audit.parent.parent
    result = sd.reconcile(sources, root, digest, reviews)
    require(json.loads(json.dumps(result)) == load(pair(state["reconciliation"])[0]), "changed evidence")
    # Independently prove that the packet actually displayed the original text at each token.
    for k in sd.WRITERS:
        mapper = load(root / "private" / (k + "-map.json"))
        docs = {key: (q, d) for key, q, d, _ in sd.matrix(sd.read_lines(*sources[other(k)]))}
        for r in read(named(root / k / "packet.jsonl")):
            require(set(r) == {"pair_token", "query", "document"} and
                    docs.pop(tuple(mapper.pop(r["pair_token"]))) == (r["query"], r["document"]),
                    "packet document binding")
        require(not mapper and not docs, "incomplete packet")
    return result


def shape(row):
    return [len(row["facts"]), len(row["queries"]),
            sorted(f["lang"] for f in row["facts"]), sorted(q["lang"] for q in row["queries"])]


def adjudicate(state, checks, out, carry=None):
    result = inventory(state)
    evidence = result["evidence"]
    drafts = {s["scenario_id"]: s for a in sd.WRITERS for s in read(state["authors"][a])}
    by_key = {tuple(e["key"]): e for e in evidence}
    disagreements = result["rewrite"]
    issues, inspected = {}, set()
    if carry:
        prev = verified(*pair(carry))
        for sid, digest in prev["retained"].items():
            require(sid not in disagreements and sha(lines([drafts[sid]])) == digest, "changed retained scene")
            inspected.add(sid)
    for item in checks:
        for record in read(item):
            sid = record["scenario_id"]
            require(sid not in disagreements and sid not in inspected and
                    record["checked"] == len(drafts[sid]["pairs"]) and isinstance(record["issues"], list),
                    f"reason audit mismatch {sid}")
            inspected.add(sid)
            for issue in record["issues"]:
                key = sid, issue["query_id"], issue["fact_id"]
                require(key in by_key and sd.plain(issue["reason"]), "invalid issue")
                issues.setdefault(sid, []).append(issue)
    require(inspected == set(drafts) - set(disagreements), "incomplete reason review")
    rejected = set(disagreements) | set(issues)
    retained = {k: sha(lines([v])) for k, v in drafts.items() if k not in rejected}
    tally = Counter((e["author"], e["original"]["label"], e["review"]["label"]) for e in evidence)
    report = dict(**state, checks=checks, carry=carry, reviewer="GPT cross-review / reason audit",
                  evidence_sha256=sha(lines(evidence)), reviewed=sum(len(drafts[k]["pairs"]) for k in inspected),
                  conflict_scenarios=sorted(rejected), label_disputes=disagreements, reason_issues=issues,
                  retained=retained, retained_pairs=sum(len(drafts[k]["pairs"]) for k in retained),
                  distribution={"/".join(k): n for k, n in sorted(tally.items())},
                  revision_script_sha256=file_sha(Path(__file__)))
    save(out, report)
    return report


def assignments(report, writer):
    draft = read(report["authors"][writer])
    for s in sorted(draft, key=lambda v: v["scenario_id"]):
        sid = s["scenario_id"]
        if sid in report["conflict_scenarios"]:
            nf, nq, fs, qs = shape(s)
            ts = sd.targets(s)
            tags = set().union(*(set(q["tags"]) for q in s["queries"] if len(ts[q["query_id"]]) >= 2))
            yield dict(scenario_id=sid, facts=nf, queries=nq, fact_languages=dict(Counter(fs)),
                       query_languages=dict(Counter(qs)), suggested_multi=sorted(tags.intersection(sd.MULTI)))


def replace(draft, patches, rejected):
    before = {s["scenario_id"]: s for s in draft}
    changes = {s["scenario_id"]: s for s in patches}
    require(len(changes) == len(patches) and set(changes) == rejected.intersection(before), "wrong replacements")
    for sid, row in changes.items():
        old = before[sid]
        require(shape(old) == shape(row), f"{sid}: changed quota")
        for items, text in (("facts", "content"), ("queries", "text")):
            a, b = [{sd.norm(x[text]) for x in v[items]} for v in (old, row)]
            require(a.isdisjoint(b), f"{sid}: recycled text")
    return [changes.get(k, s) for k, s in before.items()]


def prepare(previous, patches, out, seed):
    prev = verified(*pair(previous))
    inventory(prev)
    rejected = set(prev["conflict_scenarios"])
    require(rejected and seed > 0, "missing replacement or new seed")
    docs, authors = {}, {}
    for k in sd.WRITERS:
        docs[k] = replace(read(prev["authors"][k]), read(patches[k]) if k in patches else [], rejected)
        sd.validate(docs[k], "sealed", k, complete=True)
    sd.validate(sum(docs.values(), []), "sealed")
    kept = {s["scenario_id"]: sha(lines([s])) for rows in docs.values() for s in rows
            if s["scenario_id"] not in rejected}
    require(kept == prev["retained"], "retained hash mismatch")
    out.mkdir(parents=True, exist_ok=False)
    for k in sd.WRITERS:
        path = out / "private" / (k + ".jsonl")
        put(path, lines(docs[k]))
        authors[k] = named(path)
    delta = {}
    for reviewer in sd.WRITERS:
        rows = [s for s in docs[other(reviewer)] if s["scenario_id"] in rejected]
        entries = list(sd.matrix(rows))
        if not entries:
            continue
        rng = random.Random(f"scenario-v1/review/{seed}/{other(reviewer)}")
        rng.shuffle(entries)
        mapping, packet = {}, []
        for key, q, d, _ in entries:
            token = f"{rng.getrandbits(128):032x}"
            require(token not in mapping, "token collision")
            mapping[token] = key
            packet.append(dict(pair_token=token, query=q, document=d))
        path = out / reviewer / "packet.jsonl"
        secret = out / "private" / (reviewer + "-map.json")
        put(path, lines(packet))
        save(secret, mapping)
        delta[reviewer] = dict(packet=named(path), mapping=named(secret), count=len(packet))
    dest = out / "private" / "revision.json"
    save(dest, dict(previous=previous, replacements=patches, authors=authors, seed=seed, delta=delta))
    return named(dest)


def finish(plan, reviews, out):
    revision = verified(*pair(plan))
    prev = verified(*pair(revision["previous"]))
    inventory(prev)
    require(reviews.keys() == revision["delta"].keys(), "wrong reviewers")
    rejected = set(prev["conflict_scenarios"])
    prior = pair(prev["audit"])[0].parent.parent
    audit = dict(seed=revision["seed"], revision=plan, new_reviews=reviews, authors={}, packets={})
    merged = {}
    for k in sd.WRITERS:
        author = other(k)
        source = revision["authors"][author]
        new = read(source)
        patches = revision["replacements"]
        expected = replace(read(prev["authors"][author]), read(patches[author]) if author in patches else [], rejected)
        require(lines(expected) == lines(new), "manuscript replacement mismatch")
        audit["authors"][author] = dict(sha256=source[1], counts=sd.validate(new, "sealed", author, complete=True))
        old_map = load(prior / "private" / (k + "-map.json"))
        mapping = {t: key for t, key in old_map.items() if key[0] not in rejected}
        old_rows = read(prev["reviews"][k])
        packet = [r for r in read(named(prior / k / "packet.jsonl")) if r["pair_token"] in mapping]
        answers = [r for r in old_rows if r["pair_token"] in mapping]
        if k in reviews:
            d = revision["delta"][k]
            extra = verified(*pair(d["mapping"]))
            require(not extra.keys() & old_map.keys() and all(v[0] in rejected for v in extra.values()),
                    "reused or unauthorized review")
            add, response = read(d["packet"]), read(reviews[k])
            require([r["pair_token"] for r in add] == [r["pair_token"] for r in response]
                    and len(response) == len(extra) == d["count"], "new receipt mismatch")
            mapping.update(extra)
            packet.extend(add)
            answers.extend(response)
        merged[k] = packet, answers, mapping
    out.mkdir(parents=True, exist_ok=False)
    state = dict(authors=revision["authors"], reviews={})
    for k, (packet, answers, mapping) in merged.items():
        f = out / k / "packet.jsonl"
        m = out / "private" / (k + "-map.json")
        a = out / k / "review.jsonl"
        put(f, lines(packet))
        put(a, lines(answers))
        save(m, mapping)
        audit["packets"][k] = dict(author=other(k), count=len(packet), packet_sha256=file_sha(f), map_sha256=file_sha(m))
        state["reviews"][k] = named(a)
    audit_path = out / "private/audit.json"
    save(audit_path, audit)
    state["audit"] = named(audit_path)
    reconciled = sd.reconcile({k: pair(v) for k, v in state["authors"].items()}, out, file_sha(audit_path),
                              {k: pair(v) for k, v in state["reviews"].items()})
    result = out / "private/reconciliation.json"
    save(result, reconciled)
    state["reconciliation"] = named(result)
    inventory(state)
    save(out / "private/state.json", state)
    return named(out / "private/state.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "finish", "adjudicate"])
    parser.add_argument("--input", nargs=2, required=True, metavar=("RELATIVE_FILE", "SHA256"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--check", nargs=2, action="append", default=[])
    parser.add_argument("--carry", nargs=2)
    for key in sd.WRITERS:
        parser.add_argument("--" + key, nargs=2)
    args = parser.parse_args()
    refs = {k: getattr(args, k) for k in sd.WRITERS if getattr(args, k)}
    if args.command == "prepare":
        print(prepare(args.input, refs, args.out, args.seed))
    elif args.command == "finish":
        print(finish(args.input, refs, args.out))
    else:
        adjudicate(verified(*pair(args.input)), args.check, args.out, args.carry)
        print(named(args.out))
