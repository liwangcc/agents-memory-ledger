"""第一阶段：核对原始文件哈希，生成隐藏原始标签的审计材料。

只输出问题、事实正文、关键词和定位编号；类别（kind）和答案（wanted）不落到任何供审阅的文件里。
消息按固定种子打乱显示，防止原始顺序泄漏类别；显示编号到原始索引的映射存在 _map.json，冻结前不读。
"""
import hashlib
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parents[3]
DATA = Path("C:/aiprojects/hermes-optimization/memory/recall-race/finetune/data")
MANIFEST = ROOT / "training/runs/judge-q3r-0.6b-20261213-1/manifest.json"
DEV = {"lib_10", "lib_20", "lib_30"}
EXCLUDED = {("lib_05", 18)}
BLIND = HERE / "blind"


def main():
    meta = json.loads(MANIFEST.read_text(encoding="utf-8"))
    recorded = {Path(f["path"]).stem: f for f in meta["data"]["files"] if Path(f["path"]).name.startswith("lib_")}
    if sorted(recorded) != [f"lib_{n:02d}" for n in range(1, 31)]:
        sys.exit("manifest 中的库清单不是 lib_01..lib_30")
    BLIND.mkdir(parents=True, exist_ok=True)
    report, mapping, total_msgs = [], {}, 0
    for name in sorted(recorded):
        raw = (DATA / f"{name}.json").read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        ok = sha == recorded[name]["sha256"]
        report.append(dict(library=name, sha256=sha, manifest_sha256=recorded[name]["sha256"], match=ok,
                           split=recorded[name]["split"]))
        if not ok:
            sys.exit(f"{name} 的 SHA256 与 manifest 不一致")
        if (recorded[name]["split"] == "dev") != (name in DEV):
            sys.exit(f"{name} 的划分与预期不符")
        if name in DEV:
            continue
        lib = json.loads(raw)
        if (len(lib["msgs"]), len(lib["facts"])) != (36, 24):
            sys.exit(f"{name} 规模不是 36 条消息 / 24 条事实")
        if [f[0] for f in lib["facts"]] != [f"a{i}" for i in range(1, 25)]:
            sys.exit(f"{name} 事实编号不是 a1..a24")
        if any(len(m) != 3 for m in lib["msgs"]) or any(len(f) != 3 for f in lib["facts"]):
            sys.exit(f"{name} 行结构不是三元组")
        kept = [i for i in range(36) if (name, i) not in EXCLUDED]
        order = kept[:]
        random.Random(f"audit-20261213-claude-{name}").shuffle(order)
        mapping[name] = {f"m{pos:02d}": idx for pos, idx in enumerate(order, 1)}
        total_msgs += len(order)
        lines = [f"# {name}", "", "## 事实"]
        for key, content, kw in lib["facts"]:
            lines.append(f"{key}: {content}")
            lines.append(f"    关键词: {', '.join(kw) if kw else '（无）'}")
        lines += ["", "## 消息（已打乱）"]
        for display, idx in mapping[name].items():
            lines.append(f"{display}: {lib['msgs'][idx][1]}")
        (BLIND / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        other = sorted(set(lib) - {"msgs", "facts"})
        if other:
            print(name, "其他顶层字段（未展示内容）:", other)
    (BLIND / "_map.json").write_text(json.dumps(mapping, indent=1) + "\n", encoding="utf-8")
    (HERE / "sha256-check.json").write_text(json.dumps(dict(
        manifest=str(MANIFEST.relative_to(ROOT).as_posix()),
        manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        all_match=all(r["match"] for r in report), files=report), indent=1) + "\n", encoding="utf-8")
    print("哈希全部一致:", all(r["match"] for r in report), "| 训练库", len(mapping), "| 消息", total_msgs,
          "| 训练对", total_msgs * 24)


if __name__ == "__main__":
    main()
