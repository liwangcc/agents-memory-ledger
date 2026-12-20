"""Scenario-v1 structural validation, independent pair review, splits and batching."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re

from scenario_keywords import SPEC, check_words, load, production, put, render, require, save
from task_recall import lines, norm, obj, sha
from v4_data import file_sha

SCHEMA = SPEC / "scenario.schema.json"
WRITERS = {"gpt": "g", "gemini": "m"}
MULTI = ("aggregate", "constraints", "comparison", "combine")
LABELS = {"YES", "NO", "UNCERTAIN"}


def read_lines(path, expected):
    raw = path.read_bytes()
    require(sha(raw) == expected, "file SHA mismatch")
    require(raw and raw.endswith(b"\n") and b"\r" not in raw and not raw.startswith(b"\xef\xbb\xbf"),
            "expected UTF-8 LF without BOM")
    for n, line in enumerate(raw.splitlines(), 1):
        try:
            row = json.loads(line.decode("utf-8"), object_pairs_hook=obj)
            require(isinstance(row, dict), "expected object")
        except (ValueError, TypeError):
            raise ValueError(f"line {n}: malformed JSON or duplicate key") from None
        yield row


def plain(text):
    return isinstance(text, str) and text == text.strip() and bool(norm(text)) and text.isprintable() and not any(
        t in text for t in ("<|", "|>", "<Document>", "<Query>", "<Instruct>", "Keywords:", "\\n"))


def documents(row):
    return {f["fact_id"]: render(f["content"], f) for f in row["facts"]}


def targets(row):
    out = {q["query_id"]: set() for q in row["queries"]}
    for p in row["pairs"]:
        if p["label"] == "YES":
            out[p["query_id"]].add(p["fact_id"])
    return out


def validate(rows, mode="draft", writer=None, *, complete=False):
    from jsonschema import Draft202012Validator
    require(mode in {"draft", "sealed", "blind"}, "bad validation mode")
    schema = Draft202012Validator(load(SCHEMA))
    require(rows and (mode != "blind" or writer is None), "wrong input purpose")
    check = production()
    seen, texts, counts = set(), set(), Counter()
    for n, row in enumerate(rows, 1):
        error = next(schema.iter_errors(row), None)
        if error:
            raise ValueError(f"line {n}: {error.validator} at {list(error.path)}")
        sid = row["scenario_id"]
        require(sid not in seen and re.fullmatch("[a-z0-9][a-z0-9-]{2,39}", sid), f"line {n}: scenario ID")
        seen.add(sid)
        if writer:
            require(re.fullmatch(WRITERS[writer] + r"-(?:0[0-9][1-9]|0[1-9]0|100)", sid), f"{sid}: writer ID")
        facts, queries = row["facts"], row["queries"]
        fs = {f["fact_id"]: f for f in facts}
        qs = {q["query_id"]: q for q in queries}
        for prefix, coll, seq in [("f", fs, facts), ("q", qs, queries)]:
            require(set(coll) == {f"{prefix}{i+1}" for i in range(len(seq))}, f"{sid}: {prefix} inventory")
        for k, entry in (fs | qs).items():
            s = entry.get("content", entry.get("text"))
            require(plain(s) and norm(s) not in texts, f"{sid}/{k}: invalid or duplicate text")
            texts.add(norm(s))
            if k in fs:
                try:
                    check_words(entry["title"], entry["keywords"])
                    require(all(plain(w) and w != k and w != sid for w in [entry["title"], *entry["keywords"]]),
                            "bad metadata")
                    require(check(s, entry) == render(s, entry), "document mismatch")
                except ValueError:
                    raise ValueError(f"{sid}/{k}: keyword rendering") from None
        terms = {norm(w) for f in facts for w in [f["title"], *f["keywords"]]}
        require(not any(norm(q["text"]) in terms for q in queries), f"{sid}: whole query as keyword")
        remaining = {(q, f) for q in qs for f in fs}
        labels, cross, reasons = set(), set(), set()
        for p in row["pairs"]:
            key = q, f = p["query_id"], p["fact_id"]
            require(key in remaining, f"{sid}/{q}/{f}: duplicate or unknown pair")
            remaining.remove(key)
            reason, label = p["reason"], p["label"]
            require(plain(reason) and norm(reason) not in {"相关", "无关", "主题相近", "yes", "no"}
                    and norm(reason) not in reasons, f"{sid}/{q}/{f}: invalid or repeated reason")
            reasons.add(norm(reason))
            require(mode == "draft" or label != "UNCERTAIN", f"{sid}/{q}/{f}: unresolved")
            labels.add(label)
            counts[label] += 1
            if fs[f]["lang"] != qs[q]["lang"]:
                cross.add(label)
                counts[fs[f]["lang"] + "_to_" + qs[q]["lang"] + "_" + label] += 1
        if remaining:
            raise ValueError(f"{sid}: missing {sorted(remaining)[0]}")
        counts.update(scenarios=1, facts=len(fs), queries=len(qs), pairs=len(row["pairs"]))
        counts[f"shape_{len(fs)}x{len(qs)}"] += 1
        if "UNCERTAIN" in labels:
            counts["rewrite"] += 1
            continue
        t = targets(row)
        nums = [min(len(v), 2) for v in t.values()]
        require(set(nums) == {0, 1, 2}, f"{sid}: zero/single/multi coverage")
        counts.update(["zero", "single", "multi"][v] for v in nums)
        tt = set().union(*(set(qs[k]["tags"]) for k, v in t.items() if len(v) >= 2))
        counts.update(tt & set(MULTI))
        if mode != "blind":
            require(any(2 <= len(v) < len(fs) for v in t.values()), f"{sid}: missing multi distractor")
            require(any("low_overlap" in qs[k]["tags"] and v for k, v in t.items()), f"{sid}: low overlap")
            for tag in ("action_stage", "condition_state"):
                require(any(tag in q["tags"] for q in queries), f"{sid}: missing {tag}")
            require(not cross or (cross == {"YES", "NO"} and any("cross_language" in q["tags"] for q in queries)),
                    f"{sid}: cross language coverage")
    if complete and writer:
        require(len(seen) == 100 and all(counts[tag] >= 15 for tag in MULTI), "writer quota")
    if complete or mode == "blind":
        require(all(counts[d + "_" + label] for d in ("en_to_zh", "zh_to_en") for label in ("YES", "NO")),
                "missing cross-language coverage")
    if mode == "blind":
        require(len(seen) >= 50, "insufficient independent scenarios")
    return dict(counts)


def split_key(row):
    fields = dict(facts=sorted((f["title"], f["content"], f["keywords"]) for f in row["facts"]),
                  queries=sorted(q["text"] for q in row["queries"]))
    raw = json.dumps(fields, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return sha(b"scenario-v1/split/0\n" + raw)


def partition(rows):
    ranked = sorted((split_key(r), r["scenario_id"]) for r in rows)
    require(len(ranked) == len({x[0] for x in ranked}) == len({x[1] for x in ranked}) == 100, "split inventory")
    return {s: dict(split="dev" if i < 10 else "train", digest=k) for i, (k, s) in enumerate(ranked)}


def matrix(rows):
    for r in rows:
        doc = documents(r)
        qs = {q["query_id"]: q["text"] for q in r["queries"]}
        for p in r["pairs"]:
            q, f = p["query_id"], p["fact_id"]
            yield (r["scenario_id"], q, f), qs[q], doc[f], p


def blind_review(sources, dest, *, seed=0):
    require(set(sources) == set(WRITERS), "need both authors")
    drafts, receipt = {}, dict(seed=seed, authors={}, packets={})
    for author, (path, digest) in sources.items():
        drafts[author] = list(read_lines(path, digest))
        counts = validate(drafts[author], "draft", author, complete=True)
        require(not counts.get("UNCERTAIN"), "rewrite uncertain drafts")
        receipt["authors"][author] = dict(sha256=digest, counts=counts)
    validate(sum(drafts.values(), []), "sealed")
    dest.mkdir(parents=True, exist_ok=False)
    for author in sorted(drafts):
        reviewer, = set(WRITERS) - {author}
        rng = random.Random(f"scenario-v1/review/{seed}/{author}")
        entries = list(matrix(drafts[author]))
        rng.shuffle(entries)
        packet, mapping = [], {}
        for key, q, doc, _ in entries:
            token = f"{rng.getrandbits(128):032x}"
            require(token not in mapping, "token collision")
            mapping[token] = key
            packet.append(dict(pair_token=token, query=q, document=doc))
        path = dest / reviewer / "packet.jsonl"
        secret = dest / "private" / f"{reviewer}-map.json"
        put(path, lines(packet))
        save(secret, mapping)
        receipt["packets"][reviewer] = dict(author=author, packet_sha256=file_sha(path),
                                            map_sha256=file_sha(secret), count=len(entries))
    save(dest / "private/audit.json", receipt)
    return receipt


def reconcile(sources, dest, audit_sha, reviews):
    audit = dest / "private/audit.json"
    require(file_sha(audit) == audit_sha and set(sources) == set(reviews) == set(WRITERS), "review inputs")
    receipt, bad, evidence = load(audit), {}, []
    for reviewer, (path, digest) in reviews.items():
        info = receipt["packets"][reviewer]
        author = info["author"]
        require(author in WRITERS and author != reviewer and file_sha(dest / reviewer / "packet.jsonl")
                == info["packet_sha256"], "reviewer/packet mismatch")
        secret = dest / "private" / f"{reviewer}-map.json"
        require(file_sha(secret) == info["map_sha256"], "changed mapping")
        mapping = load(secret)
        manuscript, expected = sources[author]
        require(expected == receipt["authors"][author]["sha256"], "draft changed")
        original = {k: p for k, _, _, p in matrix(read_lines(manuscript, expected))}
        for r in read_lines(path, digest):
            require(set(r) == {"pair_token", "label", "reason"} and r["pair_token"] in mapping,
                    "unexpected review or token")
            key = tuple(mapping.pop(r["pair_token"]))
            p = original.pop(key)
            require(r["label"] in LABELS and plain(r["reason"]) and len(r["reason"]) <= 280
                    and norm(r["reason"]) not in {"相关", "无关", "主题相近", "yes", "no"}, "review reason")
            if r["label"] != p["label"] or "UNCERTAIN" in (p["label"], r["label"]):
                bad.setdefault(key[0], []).append(key[1:])
            evidence.append(dict(key=key, author=author, reviewer=reviewer, original=p, review=r))
        require(not original and not mapping, "incomplete review")
    return dict(rewrite=bad, evidence=evidence, requires_reason_review=True)


def schedules(base, indices, seed=0):
    """Add contiguous shuffled scenes without reordering any B1 batch."""
    rng = random.Random(seed)
    for old in base:
        sids = sorted(indices)
        rng.shuffle(sids)
        flat, lengths = [], []
        segment_start = 0
        for sid in sids:
            questions = sorted(indices[sid])
            rng.shuffle(questions)
            for q in questions:
                cells = list(indices[sid][q])
                rng.shuffle(cells)
                flat.extend(cells)
            if len(flat) % 16 == 0 or sid == sids[-1]:
                lengths.append((segment_start, len(flat)))
                segment_start = len(flat)
        require(flat and len(set(flat)) == len(flat), "empty or repeated training cell")
        out, i = [], 0
        for a, b in lengths:
            insert = round((a+b)*len(old)/(2*len(flat)))
            out.extend(old[i:insert])
            out.extend(flat[j:min(j+16, b)] for j in range(a, b, 16))
            i = insert
        yield out + old[i:], max(b-a for a, b in lengths)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["validate", "review", "reconcile"])
    p.add_argument("--mode", choices=["draft", "sealed", "blind"], default="draft")
    p.add_argument("--input", type=Path)
    p.add_argument("--sha256")
    p.add_argument("--writer", choices=WRITERS)
    p.add_argument("--complete", action="store_true")
    p.add_argument("--dir", type=Path)
    p.add_argument("--audit-sha")
    p.add_argument("--out", type=Path)
    for name in WRITERS:
        p.add_argument("--" + name, nargs=2, metavar=("DRAFT", "SHA256"))
        p.add_argument("--" + name + "-review", nargs=2, metavar=("REVIEW", "SHA256"))
    args = p.parse_args()
    if args.command == "validate":
        report = validate(list(read_lines(args.input, args.sha256)), args.mode, args.writer, complete=args.complete)
        print(json.dumps(dict(sha256=args.sha256, counts=report, scope="structure-only")))
        return
    def sources(suffix):
        pairs = {a: getattr(args, a + suffix) for a in WRITERS}
        require(all(pairs.values()), "two files and two hashes required")
        return {a: (Path(path), digest) for a, (path, digest) in pairs.items()}
    if args.command == "review":
        blind_review(sources(""), args.dir)
        print(file_sha(args.dir / "private/audit.json"))
    else:
        result = reconcile(sources(""), args.dir, args.audit_sha, sources("_review"))
        save(args.out, result)
        print(file_sha(args.out), len(result["rewrite"]), "scenes to rewrite")


if __name__ == "__main__":
    main()
