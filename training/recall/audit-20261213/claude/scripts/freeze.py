"""冻结独立判断：显示编号映射回原始零基索引，写 independent.jsonl 和 independent.sha256。

只读 judgments/ 和 blind/_map.json，不读原始数据，不接触原始标签。已冻结则拒绝覆盖。
"""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "scripts"))
from check_judgments import load  # noqa: E402

OUT = HERE / "independent.jsonl"


def order(ids):
    return sorted(ids, key=lambda x: int(x[1:]))


def main():
    if OUT.exists():
        sys.exit("independent.jsonl 已冻结，不再覆盖")
    mapping = json.loads((HERE / "blind" / "_map.json").read_text(encoding="utf-8"))
    lines = []
    for name in sorted(mapping):
        rows = {r["d"]: r for r in load(name)}
        for display, index in sorted(mapping[name].items(), key=lambda kv: kv[1]):
            r = rows[display]
            lines.append(json.dumps(dict(library=name, message_index=index, yes=order(r["y"]),
                                         uncertain=order(r["u"]), reviewed_count=24,
                                         notes={k: r["n"][k] for k in order(r["n"])}),
                                    ensure_ascii=False, separators=(",", ":")))
    if len(lines) != 971:
        sys.exit(f"应为 971 行，实际 {len(lines)}")
    data = ("\n".join(lines) + "\n").encode("utf-8")
    OUT.write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    (HERE / "independent.sha256").write_text(f"{sha}  independent.jsonl\n", encoding="utf-8")
    print(len(lines), "lines", sha)


if __name__ == "__main__":
    main()
