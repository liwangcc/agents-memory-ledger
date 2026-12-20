"""B1 keyword overlays. No training or model dependencies."""
from collections import Counter
import argparse
import ast
import json
from pathlib import Path
import random
import re
import sys
import unicodedata

import task_recall as v2
from v4_data import file_sha

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "training/recall/scenario-v1"
B1 = SPEC / "b1"
WORK = ROOT / "benchmarks/results/scenario-v1/b1"
TASKS = ROOT / "benchmarks/task-recall-dev.json"
SOURCE = ROOT / "src/agents_memory_ledger"
SCHEMA = "v2-keywords-1"
SERVICE_SCHEMA = "service-keywords-1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)


def save(path, record):
    put(path, (json.dumps(record, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())


def load(path):
    return json.loads(path.read_bytes(), object_pairs_hook=v2.obj)


def normalized(word):
    return unicodedata.normalize("NFKC", word).casefold()


def check_words(title, keywords):
    require(isinstance(keywords, list) and 3 <= len(keywords) <= 6, "expected 3 to 6 aliases")
    seen = set()
    for w in [title, *keywords]:
        require(isinstance(w, str) and 0 < len(w) <= 40 and w.isprintable()
                and w == " ".join(w.split()).strip(" ,;") and v2.norm(w)
                and not re.search(r"[,，]|<\||\|>|\\n", w), "invalid term")
        folded = normalized(w)
        require(folded not in seen, "duplicate title or term")
        seen.add(folded)


def render(text, entry):
    check_words(entry["title"], entry["keywords"])
    return text + "\nKeywords: " + ", ".join([entry["title"], *entry["keywords"]])


def production():
    # Execute the same pure formatting helpers, with no service or database.
    sys.path.insert(0, str(ROOT / "src"))
    from agents_memory_ledger.titles import Titles
    scope = {}
    for name in ("holographic/text.py", "semantic/managed_server.py"):
        path = SOURCE / "engine" / name
        tree = ast.parse(path.read_bytes())
        tree.body = [n for n in tree.body
                     if (isinstance(n, ast.FunctionDef) and n.name in {"_join_tags", "_keywords", "judge_doc"})
                     or (isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) in {
                         "_KW", "_KW_MARK", "(_MAX_KEYWORDS, _MAX_KEYWORD_CHARS)"})]
        exec(compile(tree, str(path), "exec"), scope)
    titles = Titles(None, type("Empty", (), {"split_tags": None}), lambda _: None, None)

    def document(text, entry):
        args = dict(action="add", title=entry["title"], keywords=entry["keywords"])
        require(titles.problem("fact_store", args) is None, "invalid title")
        kw = scope["_keywords"](titles.known(args)["keywords"])
        return scope["judge_doc"](text, scope["_join_tags"]("", kw))
    return document


def inventory(rows, entries, version=SCHEMA):
    pending = {r["id"]: r["fact"] for r in rows}
    require(len(pending) == len(rows), "duplicate source ID")
    result = {}
    for e in entries:
        require(set(e) == {"schema_version", "id", "fact_sha256", "title", "keywords"}
                and e["schema_version"] == version, "unexpected fields or version")
        key = e["id"]
        require(key in pending, f"extra or duplicate ID {key}")
        text = pending.pop(key)
        require(e["fact_sha256"] == v2.sha(text.encode()), f"wrong source {key}")
        check_words(e["title"], e["keywords"])
        require(e["title"] != key, "ID used as title")
        result[key] = e
    require(not pending, f"missing {len(pending)} entries")
    return result


def sealed(rows, path, sha, version=SCHEMA):
    raw = path.read_bytes()
    require(v2.sha(raw) == sha, "keyword overlay SHA mismatch")
    entries = [json.loads(line, object_pairs_hook=v2.obj) for line in raw.splitlines()]
    return inventory(rows, entries, version)


def assignments(folder, rows):
    facts = [r["fact"] for r in rows]
    require(len(facts) == len(set(facts)) == 1818, "wrong fact inventory")
    random.Random(0).shuffle(facts)
    hashes, by_text = {}, {}
    for i in range(3):
        src, out = [folder / f"{f}{i}.tsv" for f in ("input", "output")]
        shard = facts[i*606:(i+1)*606]
        expected = "".join(f"{j}\t{t}\n" for j, t in enumerate(shard, 1)).encode()
        require(src.read_bytes() == expected, "fact-only input changed")
        hashes.update({p.name: file_sha(p) for p in (src, out)})
        lines = out.read_text("utf-8").splitlines()
        require(len(lines) == len(shard), "short shard")
        for j, (text, line) in enumerate(zip(shard, lines, strict=True), 1):
            key, title, *kw = line.split("|")
            require(key == str(j), f"wrong output key {i}/{j}")
            try:
                check_words(title, kw)
            except ValueError as exc:
                raise ValueError(f"{i}/{j}: {exc}") from exc
            by_text[text] = dict(title=title, keywords=kw, fact_sha256=v2.sha(text.encode()))
    return hashes, by_text


def seal(folder, dest):
    rows, receipt = v2.sealed(v2.REVIEWED)
    tasks = load(TASKS)
    hashes, by_text = assignments(folder, rows + tasks)
    check = production()
    report = dict(seed=0, version="b1", authored_by="GPT", generation_seed=None,
                  original_sha256=receipt["dataset_sha256"], task_fixture_sha256=file_sha(TASKS),
                  work=hashes, outputs={}, splits={})
    outputs = {}
    for key, source, version in [("v2", rows, SCHEMA), ("service", tasks, SERVICE_SCHEMA)]:
        entries = [dict(schema_version=version, id=r["id"], **by_text[r["fact"]]) for r in source]
        inventory(source, entries, version)
        stats = {}
        for r, e in zip(source, entries, strict=True):
            doc = render(r["fact"], e)
            require(doc == check(r["fact"], e), f"service document mismatch {r['id']}")
            split = r.get("split", "service")
            c = stats.setdefault(split, Counter())
            c["facts"] += 1
            c[f"terms_including_title_{1+len(e['keywords'])}"] += 1
            c["max_document_chars"] = max(c["max_document_chars"], len(doc))
            c["english_body"] += not bool(re.search("[\u4e00-\u9fff]", r["fact"]))
            for field in ("yes", "no") if key == "v2" else ("applies", "out_of_scope"):
                prompt = v2.norm(r[field])
                words = [v2.norm(t) for t in [e["title"], *e["keywords"]]]
                require(prompt not in words, f"query copied in {r['id']}")
                c[field + "_has_keyword_match"] += any(w and w in prompt for w in words)
        name = key + "-keywords.jsonl"
        outputs[name] = v2.lines(entries)
        report["outputs"][name] = v2.sha(outputs[name])
        report["splits"].update(stats)
    require(not any((dest / name).exists() for name in [*outputs, "audit.json"]), "already sealed")
    for name, data in outputs.items():
        put(dest / name, data)
    save(dest / "audit.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK / "work")
    parser.add_argument("--dest", type=Path, default=B1)
    args = parser.parse_args()
    seal(args.work, args.dest)
