"""校验逐库判断文件的格式和覆盖（不读原始标签），并更新 progress.json。

每库一个 judgments/lib_XX.jsonl，每行 {"d":显示编号,"y":[YES],"u":[UNCERTAIN],"n":{事实:说明}}。
未列出的事实是审阅后判 NO。校验只看盲审材料里的显示编号和事实编号。
"""
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent.parent
FACTS = {f"a{i}" for i in range(1, 25)}


def displays(name):
    text = (HERE / "blind" / f"{name}.md").read_text(encoding="utf-8")
    return re.findall(r"^(m\d\d): ", text, flags=re.M)


def load(name):
    rows, seen = [], set()
    for n, line in enumerate((HERE / "judgments" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines(), 1):
        row = json.loads(line)
        if set(row) - {"d", "y", "u", "n"}:
            sys.exit(f"{name}:{n} 多余字段")
        y, u, notes = row.get("y", []), row.get("u", []), row.get("n", {})
        if row["d"] in seen or len(set(y)) != len(y) or len(set(u)) != len(u):
            sys.exit(f"{name}:{n} 重复")
        if not set(y) | set(u) | set(notes) <= FACTS or set(y) & set(u):
            sys.exit(f"{name}:{n} 事实编号无效或 yes/uncertain 重叠")
        if not set(u) <= set(notes) or not set(notes) <= set(y) | set(u):
            sys.exit(f"{name}:{n} 每个 uncertain 必须有说明；说明只能挂在 yes/uncertain 上")
        seen.add(row["d"])
        rows.append(dict(d=row["d"], y=y, u=u, n=notes))
    expected = displays(name)
    if sorted(seen) != sorted(expected):
        sys.exit(f"{name} 消息覆盖不全: 缺 {sorted(set(expected) - seen)} 多 {sorted(seen - set(expected))}")
    return rows


def main():
    libraries = sorted(p.stem for p in (HERE / "blind").glob("lib_*.md"))
    done = {}
    for name in libraries:
        if (HERE / "judgments" / f"{name}.jsonl").exists():
            rows = load(name)
            done[name] = dict(messages=len(rows), pairs=len(rows) * 24, yes=sum(len(r["y"]) for r in rows),
                              uncertain=sum(len(r["u"]) for r in rows))
    total = sum(len(displays(n)) for n in libraries)
    reviewed = sum(v["messages"] for v in done.values())
    progress = dict(stage="blind-review", libraries_total=len(libraries), libraries_done=len(done),
                    messages_total=total, messages_reviewed=reviewed, pairs_total=total * 24,
                    pairs_reviewed=reviewed * 24, coverage=round(reviewed / total, 4),
                    remaining=[n for n in libraries if n not in done], per_library=done)
    (HERE / "progress.json").write_text(json.dumps(progress, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"done {len(done)}/{len(libraries)} libs, {reviewed}/{total} msgs, yes={sum(v['yes'] for v in done.values())}, "
          f"uncertain={sum(v['uncertain'] for v in done.values())}")


if __name__ == "__main__":
    main()
