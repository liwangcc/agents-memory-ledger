"""Prepare and seal the two independent task-applicability manuscripts. No training."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "training/recall/task-v2"
REVIEWED = HERE / "reviewed"
RACE = ROOT.parent / "hermes-optimization/memory/recall-race"
WRITERS = {"C": "codex.jsonl", "Q": "qwen.jsonl"}
COUNTS = dict(task=300, generic=200, implicit=200, attribute=150, cross=100, boundary=50)
FIELDS = ("fact", "yes", "no")
LABELS = ("yes", "no")
RELABEL = ROOT / "results/old-label-audit-20261218/generic-relabel.json"
RELABEL_SHA = "a6de24d5d5174881da8536ccf7158b1947aa303d62f120dfff7c4552bcc0fa57"
PRE_RELABEL_SHA = "30acdfd61de2009ac83d994c2ea39046f5ccaa95a8de4f0ebb35c773348244e5"
REVIEWED_SHA = "88abef6f097ac96226205976c0a69b8df9eec1eee01eefacd6a0663cf9a36bd6"
ENCODED = {"train": "52a18f4849701868f0d3e640342ede0619747af1baffc452a90235a48a6b3f52",
           "dev": "170dbddef3232493455d6d96afb32fa98b4397c00ecab66d35cf9991bcc24f82"}


def sha(raw):
    return sha256(raw).hexdigest()


def norm(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def lines(data):
    return b"".join((json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode() for r in data)


def target(row, field):
    """yes/no are stable question slots and key suffixes, even for two positives."""
    if field not in LABELS:
        raise ValueError("unknown question slot")
    return int(field == "yes" or row.get("no_label") == "YES")


def relabel(rows):
    """Apply the approved changes after splitting so text, groups and order stay fixed."""
    raw = RELABEL.read_bytes()
    if sha(raw) != RELABEL_SHA or sha(lines(rows)) != PRE_RELABEL_SHA:
        raise ValueError("unexpected generic relabel list or source dataset")
    plan = json.loads(raw, object_pairs_hook=obj)
    pending = {r["id"]: r["split"] for r in plan["rows"]}
    if len(pending) != len(plan["rows"]) or Counter(pending.values()) != {"train": 148, "dev": 20}:
        raise ValueError("invalid generic relabel inventory")
    result = []
    for r in rows:
        if r["id"] in pending:
            if r["kind"] != "generic" or pending.pop(r["id"]) != r["split"]:
                raise ValueError(f"wrong category or split for {r['id']}")
            r = dict(r, no_label="YES")
        result.append(r)
    if pending or sha(lines(result)) != REVIEWED_SHA:
        raise ValueError("incomplete generic relabel")
    return result


def relabel_receipt(rows):
    return dict(source_sha256=PRE_RELABEL_SHA, plan_sha256=RELABEL_SHA,
                no_to_yes=dict(Counter(r["split"] for r in rows if target(r, "no"))),
                targets={s: dict(Counter("YES" if target(r, k) else "NO"
                                         for r in rows if r["split"] == s for k in LABELS))
                         for s in ("train", "dev")})


def obj(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate JSON field")
    return dict(pairs)


def read_writer(raw, prefix):
    rows = [json.loads(line, object_pairs_hook=obj) for line in raw.decode("utf-8").splitlines()]
    kinds = [k for k, count in COUNTS.items() for _ in range(count)]
    if len(rows) != len(kinds):
        raise ValueError(f"{prefix} incomplete: {len(rows)}/{len(kinds)}")
    for i, (r, kind) in enumerate(zip(rows, kinds, strict=True), 1):
        key = f"{prefix}{i:04}"
        if (set(r) != {"id", "kind", "family", *FIELDS} or r["id"] != key or r["kind"] != kind
                or not re.fullmatch("[a-z0-9]+(-[a-z0-9]+)*", r["family"])):
            raise ValueError(f"{key}: unexpected schema, ID, kind or family")
        for field in FIELDS:
            s = r[field]
            if (not isinstance(s, str) or not s.isprintable() or not norm(s) or s != s.strip()
                    or "<|" in s or "|>" in s or len(s) > (200 if field == "fact" else 180)):
                raise ValueError(f"{key}: invalid {field}")
        if norm(r["yes"]) == norm(r["no"]):
            raise ValueError(f"{key}: same question with both labels")
    if max(Counter(r["family"] for r in rows).values()) > 4:
        raise ValueError(f"{prefix}: more than four pairs per family")
    return rows


def external(race):
    # Never copy held-out questions into reports. The old 27/3 split stays intact.
    for n in range(1, 31):
        lib = json.loads((race / f"finetune/data/lib_{n:02}.json").read_bytes())
        if (len(lib["facts"]), len(lib["msgs"])) != (24, 36):
            raise ValueError("wrong replay inventory")
        for _, q, _ in lib["msgs"]:
            yield q
        for _, f, _ in lib["facts"]:
            yield f
    base = sorted((race / "pack/base_rows").glob("*.jsonl"))
    if not base:
        raise ValueError("missing history")
    for path in base:
        for line in path.read_bytes().splitlines():
            yield json.loads(line)["q"]
    stores = json.loads((race / "pack/stores.json").read_bytes())
    for store in stores.values():
        for f in store["facts"]:
            yield f["content"]
    probe = json.loads((race / "round2/task_probe.json").read_bytes())
    for case in probe["tasks"] + probe["none"]:
        yield case["q"]
    for name in ("synthetic-semantic", "synthetic-two-hop", "synthetic"):
        fixture = json.loads((ROOT / f"benchmarks/{name}.json").read_bytes())
        for f in fixture["facts"]:
            yield f["content"]
        for q in fixture["queries"]:
            yield q["text"]
    for r in json.loads((ROOT / "benchmarks/task-recall-dev.json").read_bytes()):
        for field in ("fact", "applies", "out_of_scope"):
            yield r[field]


def grams(text):
    masked = re.sub(r"[0-9０-９一二三四五六七八九十百千万零]+", "#", norm(text))
    return {masked[i:i + 3] for i in range(max(1, len(masked) - 2))}


def neighbors(texts):
    sizes, posting = [], defaultdict(list)
    for i, text in enumerate(texts):
        g = grams(text)
        for j, common in Counter(j for h in g for j in posting[h]).items():
            ratio = common / (len(g) + sizes[j] - common)
            if ratio >= .50:
                yield i, j, ratio
        sizes.append(len(g))
        for h in g:
            posting[h].append(i)


def embeddings(texts, model):
    import numpy as np
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(str(model.resolve()), local_files_only=True, device="cuda")
    vectors = encoder.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    if vectors.shape != (len(texts), 1024) or not np.isfinite(vectors).all():
        raise ValueError("invalid BGE-M3 vectors")
    for start in range(0, len(texts), 256):
        sim = vectors[start:start + 256] @ vectors.T
        for i, j in zip(*np.nonzero(sim >= .93), strict=True):
            if start + i > j:
                yield int(start + i), int(j), float(sim[i, j])


def split(rows, protected, model=None, exclusions=None):
    """Connect near twins before splitting. Deliberate crossed negatives need their other facts."""
    blocked = dict(exclusions or {})
    parent = {r["id"]: r["id"] for r in rows}
    if not set(blocked) <= parent.keys():
        raise ValueError("unknown manual exclusion")

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def join(a, b):
        lo, hi = sorted((root(a), root(b)))
        parent[hi] = lo

    families, pairs, refs = {}, {}, defaultdict(list)
    for i, r in enumerate(rows):
        key = r["id"]
        join(key, families.setdefault(r["family"], key))
        for field in FIELDS:
            s = r[field]
            if len(s) < (6 if field == "fact" else 4):
                blocked[key] = f"short {field}"
            refs[s].append((i, field))
        for field in LABELS:
            p = norm(r["fact"]), norm(r[field])
            other, label = pairs.setdefault(p, (key, field))
            if field != label:
                raise ValueError(f"conflicting labels {other}/{key}")
            if key != other:
                blocked[key] = "duplicate pair " + other
    # Exact equality of a question alone does not imply equality of (question, fact).
    back = set(protected)
    texts = sorted(back | refs.keys())
    normalized = defaultdict(list)
    for t in texts:
        normalized[norm(t)].append(t)
    evidence = defaultdict(set)
    stats = Counter()

    def link(a, b, method, strong=True):
        if a not in refs and b not in refs:
            return
        if a in back or b in back:
            for i, k in refs.get(a, []) + refs.get(b, []):
                blocked[rows[i]["id"]] = f"{method} external {k}"
            return
        for i, k in refs[a]:
            for j, l in refs[b]:
                if i == j:
                    continue
                if (k == "fact") != (l == "fact"):
                    continue
                join(rows[i]["id"], rows[j]["id"])
                if k == l and strong:
                    evidence[min(i, j), max(i, j)].add(k)
                stats[method] += 1

    for same in normalized.values():
        for p, t in enumerate(same):
            for u in same[:p + 1]:
                link(t, u, "exact")
    for i, j, score in neighbors(texts):
        link(texts[i], texts[j], "lexical", score >= .60)
    if model:
        for i, j, score in embeddings(texts, model):
            link(texts[i], texts[j], "semantic", score >= .95)
    for (i, j), fields in sorted(evidence.items()):
        if len(fields) >= 2 and rows[i]["id"] not in blocked:
            blocked.setdefault(rows[j]["id"], "near pair " + rows[i]["id"])
    out = []
    for row in rows:
        if row["id"] in blocked:
            continue
        group = root(row["id"])
        fold = "dev" if int(sha(group.encode()), 16) % 10 == 0 else "train"
        # Punctuation was highly correlated with one writer's labels.
        values = {k: row[k].rstrip("。?!？！. ") for k in LABELS}
        out.append({**row, **values, "group": group, "split": fold})
    return out, blocked, dict(stats)


def reviewed_exclusions(writers, original, review):
    if review["writers"] != writers or review["base_exclusions_sha256"] != sha(original):
        raise ValueError("writer drafts or original exclusions changed since review")
    exclusions = json.loads(original, object_pairs_hook=obj)
    if (not review["restore"].keys() <= exclusions.keys()
            or review["restore"].keys() & review["exclude"].keys()):
        raise ValueError("invalid restoration in review")
    for key in review["restore"]:
        del exclusions[key]
    exclusions.update(review["exclude"])
    return exclusions


def prepare(args):
    raw = {p: (HERE / name).read_bytes().replace(b"\r\n", b"\n") for p, name in WRITERS.items()}
    rows = [r for p, data in raw.items() for r in read_writer(data, p)]
    protected = sorted(set(external(args.recall_race)))
    writers = {p: sha(b) for p, b in raw.items()}
    original = (HERE / "exclude.json").read_bytes()
    review = (HERE / "review.json").read_bytes()
    exclusions = reviewed_exclusions(writers, original, json.loads(review, object_pairs_hook=obj))
    clean, blocked, links = split(rows, protected, args.embedding, exclusions)
    if args.embedding:
        clean = relabel(clean)
    counts = {s: dict(Counter(r["kind"] for r in clean if r["split"] == s)) for s in ("train", "dev")}
    if any(set(c) != set(COUNTS) for c in counts.values()):
        raise ValueError(f"missing category in split: {counts}")
    report = dict(writers=writers, excluded=blocked, links=links,
                  groups=len({r["group"] for r in clean}), counts=counts,
                  retained_by_writer=dict(Counter(r["id"][0] for r in clean)),
                  protected_count=len(protected), protected_sha256=sha(lines(protected)),
                  exclusion_sha256=sha(original), review_sha256=sha(review),
                  bge=bool(args.embedding), dataset_sha256=sha(lines(clean)))
    if args.embedding:
        report["generic_relabel"] = relabel_receipt(clean)
    print(json.dumps({**report, "excluded": len(blocked)}, indent=2))
    if args.seal:
        if not args.embedding:
            raise ValueError("BGE-M3 scan required for sealing")
        args.seal.mkdir(parents=True, exist_ok=False)
        for prefix, name in WRITERS.items():
            (args.seal / name).write_bytes(raw[prefix])
        (args.seal / "rows.jsonl").write_bytes(lines(clean))
        (args.seal / "audit.json").write_bytes((json.dumps(report, indent=2, sort_keys=True) + "\n").encode())


def sealed(folder):
    audit = json.loads((folder / "audit.json").read_bytes())
    raw = (folder / "rows.jsonl").read_bytes()
    if (not audit["bge"] or sha(raw) != audit["dataset_sha256"]
            or sha((HERE / "exclude.json").read_bytes()) != audit["exclusion_sha256"]
            or {p: sha((folder / name).read_bytes()) for p, name in WRITERS.items()} != audit["writers"]):
        raise ValueError("inputs differ from the frozen task-v2 dataset")
    rows = [json.loads(line) for line in raw.splitlines()]
    # The first archive predates the second review. Never accept it as the reviewed edition.
    if folder.resolve() == REVIEWED.resolve() or "review_sha256" in audit:
        if audit["dataset_sha256"] != REVIEWED_SHA or audit.get("generic_relabel") != relabel_receipt(rows):
            raise ValueError("missing or changed generic relabel")
        review = (HERE / "review.json").read_bytes()
        if sha(review) != audit.get("review_sha256"):
            raise ValueError("missing or changed review")
        exclusions = reviewed_exclusions(audit["writers"], (HERE / "exclude.json").read_bytes(),
                                         json.loads(review, object_pairs_hook=obj))
        if not exclusions.keys() <= audit["excluded"].keys():
            raise ValueError("review exclusions not applied")
    groups, inventory = {}, set()
    for r in rows:
        if (r["split"] not in ("train", "dev") or r["id"] in inventory or r["id"] in audit["excluded"]
                or groups.setdefault(r["group"], r["split"]) != r["split"]):
            raise ValueError("invalid split or duplicate group ID")
        inventory.add(r["id"])
    if len(inventory) + len(audit["excluded"]) != 2 * sum(COUNTS.values()):
        raise ValueError("incomplete sealed data")
    return rows, audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recall-race", type=Path, default=RACE)
    parser.add_argument("--embedding", type=Path)
    parser.add_argument("--seal", type=Path)
    prepare(parser.parse_args())
