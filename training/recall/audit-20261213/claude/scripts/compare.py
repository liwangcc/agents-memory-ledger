"""第二阶段：冻结之后读取原始标签，与独立判断逐对比较。

先校验 independent.jsonl 的哈希与 independent.sha256 一致，再读原始数据。
输出 disagreements.jsonl（每个争议对一行）；reasons.json 是冻结后补写的判断依据（只补说明，不改判断）。
"""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent.parent
DATA = Path("C:/aiprojects/hermes-optimization/memory/recall-race/finetune/data")
FACT_IDS = [f"a{i}" for i in range(1, 25)]


def frozen():
    raw = (HERE / "independent.jsonl").read_bytes()
    recorded = (HERE / "independent.sha256").read_text(encoding="utf-8").split()[0]
    if hashlib.sha256(raw).hexdigest() != recorded:
        sys.exit("independent.jsonl 与冻结哈希不一致")
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    assert len(rows) == 971 and all(r["reviewed_count"] == 24 for r in rows)
    return rows


def pairs():
    """每个训练对一条：原始标签、独立判断、文本。"""
    libs = {}
    for row in frozen():
        name = row["library"]
        if name not in libs:
            libs[name] = json.loads((DATA / f"{name}.json").read_bytes())
        lib = libs[name]
        kind, query, wanted = lib["msgs"][row["message_index"]]
        for key, content, kw in lib["facts"]:
            review = "YES" if key in row["yes"] else "UNCERTAIN" if key in row["uncertain"] else "NO"
            yield dict(library=name, lang=lib.get("lang"), theme=lib.get("theme"), message_index=row["message_index"],
                       kind=kind, query=query, wanted=list(wanted), fact_id=key, fact=content, keywords=list(kw),
                       original="YES" if key in wanted else "NO", review=review, note=row["notes"].get(key, ""))


def main():
    rows = list(pairs())
    assert len(rows) == 23304
    reasons_path = HERE / "reasons.json"
    reasons = json.loads(reasons_path.read_text(encoding="utf-8")) if reasons_path.exists() else {}
    table = Counter((r["original"], r["review"]) for r in rows)
    print("original x review:", dict(table))
    by_kind = defaultdict(Counter)
    for r in rows:
        by_kind[r["kind"]][(r["original"], r["review"])] += 1
    for kind, c in sorted(by_kind.items()):
        print(kind, dict(c))
    out, missing = [], []
    for r in rows:
        if r["original"] == r["review"]:
            continue
        key = f"{r['library']}/{r['message_index']}/{r['fact_id']}"
        reason = reasons.get(key) or r["note"]
        if not reason:
            missing.append((key, r))
        out.append(dict(library=r["library"], message_index=r["message_index"], fact_id=r["fact_id"], query=r["query"],
                        fact=r["fact"], original=r["original"], review=r["review"], reason=reason))
    (HERE / "disagreements.jsonl").write_text(
        "".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out), encoding="utf-8")
    print("disagreements", len(out), "missing reasons", len(missing))
    if "--missing" in sys.argv:
        for key, r in missing:
            print(f"{key} [{r['kind']}] orig={r['original']} review={r['review']} wanted={r['wanted']}\n  Q: {r['query']}\n  F: {r['fact'][:160]}")


if __name__ == "__main__":
    main()
