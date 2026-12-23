"""The messages record.py sends through the push path.
    python push_sets.py <main checkout> <out.json>
dev: the messages and the store push-20261222/record.py kept (GPT's 75 held-out groups, alone and in shells). locomo, long: every question
as a message before a turn; an adversarial one and one without evidence has nothing right to give."""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
main, out = Path(sys.argv[1]), Path(sys.argv[2])
old = json.loads((main / "training/runs/push-20261222/work/reads-dev.json").read_text(encoding="utf-8")); sets = {}
def title(name): group, fact = name.split("/"); return f"gpt-2 {fact}" if group == "gpt-2" else f"{group} {fact}"
facts = {k.split("|", 1)[1]: t for k, t in old["facts"].items()}; assert len({r["store"] for r in old["rows"]}) == 1
sets["dev"] = [dict(store="dev", facts={n: [title(n), t] for n, t in facts.items()}, messages=[[f"{r['id']}/{r['kind']}", r["kind"], r["q"], r["yes"]] for r in old["rows"]])]
wide = json.loads((ROOT / "training/runs/speed-20261223/work/sets.json").read_text(encoding="utf-8"))
for name in ("locomo", "long"):
    sets[name] = [dict(store=s["store"], facts={k: [k, v] for k, v in s["facts"].items()}, messages=[[q["key"], str(q["kind"]), q["q"], q["gold"]] for q in s["questions"]]) for s in wide[name]]
out.write_text(json.dumps(sets, ensure_ascii=False), encoding="utf-8")
print({n: (len(v), "stores", sum(len(s["facts"]) for s in v), "facts", sum(len(s["messages"]) for s in v), "messages") for n, v in sets.items()})
