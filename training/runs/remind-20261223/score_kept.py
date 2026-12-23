"""PLAN.md, steps 3 and 4: the adapters on the kept sets, through the sidecar's own INT8 judge. Prints counts, never text.
    python score_kept.py pack <memory dir> <pack.json> <set numbers>...            here: prompts in the trained shell
    python score_kept.py ask <pack.json> <base> <instinct.py's folder> <adapter>...   the 3080: <adapter name>.<pack name>.json
    python score_kept.py old <folder of answers>                                   here: K-A1 to K-A6 at the bars the held-out folds set
    python score_kept.py exam <memory dir> <answers.json> <adapter sha256> <bar>   here: K-A7 once; over the line, a sheet for the user beside the set"""
import collections, hashlib, json, random, sys, time
from pathlib import Path
import fit_remind as fit
HERE = Path(__file__).resolve().parent


def pack(memory, out, *numbers):
    data = json.loads((HERE / "work/data.json").read_bytes()); mark, end = "<Document>: ", "<|im_end|>\n<|im_start|>assistant\n"
    shells = {(p[:p.index(mark) + len(mark)], p[p.rindex(end):]) for p in (r["prompt"] for r in data)}; fit.require(len(shells) == 1, "more than one shell in the training data")
    (head, tail), rows = shells.pop(), [r for r in data if r["src"] == "other"]
    if "7" in numbers:
        fit.require(numbers == ("7",), "K-A7 goes alone"); raw = (Path(memory) / "keeping-acceptance-7/K-A7.json").read_bytes()
        fit.require(hashlib.sha256(raw).hexdigest().startswith("c5c56d05c95f"), "not the sealed K-A7")
        rows = [dict(id=r["ref"], src="K-A7", y=r["y"], prompt=head + r["text"] + tail) for r in json.loads(raw)]
    else:
        for n in numbers:
            text = (Path(memory) / f"keeping-acceptance{'' if n == '1' else '-' + n}.txt").read_text(encoding="utf-8")
            for y, side in zip((1, 0), text.split("\n[keep]\n")[1].split("\n[plain]\n"), strict=True):
                rows += [dict(id=f"K-A{n}/{y}/{i}", src=f"K-A{n}", y=y, prompt=head + t.strip() + tail) for i, t in enumerate(t for t in side.split("\n\n") if t.strip())]
    Path(out).write_text(json.dumps([{k: r[k] for k in ("id", "src", "y", "prompt")} for r in rows], ensure_ascii=False), encoding="utf-8")
    print(sorted(collections.Counter((r["src"], r["y"]) for r in rows).items()))


def ask(packed, base, sidecar, *adapters):
    sys.path.insert(0, sidecar); import instinct, torch
    from safetensors.torch import load_file
    rows = json.loads(Path(packed).read_text(encoding="utf-8")); shas = {a: instinct._sha(a) for a in adapters}
    instinct._ADAPTERS.update(dict.fromkeys(shas.values(), 24))  # not shipped, so not on the sidecar's list yet
    tok, net, yes, no, dev = instinct.judge("instinct-2b-int8", base, adapters[0])
    for a in adapters:
        w = load_file(a); start = time.monotonic(); scores = {}
        for name, m in net.named_modules():
            if isinstance(m, instinct.Adapted): m.a.copy_(w.pop(f"{name}.lora_A.weight")); m.b.copy_(w.pop(f"{name}.lora_B.weight"))
        fit.require(not w, "tensors left over")
        with torch.inference_mode():
            for r in rows:  # one at a time, as a message arrives
                z = net(**tok(r["prompt"], return_tensors="pt", add_special_tokens=False).to(dev), use_cache=False, logits_to_keep=1).logits[0, -1].float(); scores[r["id"]] = round((z[yes] - z[no]).item(), 4)
        out = Path(a).parent.parent / "kept" / f"{Path(a).stem}.{Path(packed).stem}.json"; out.parent.mkdir(exist_ok=True)
        fit.require(not out.exists(), f"{out.name}: asked before"); out.write_text(json.dumps(dict(adapter=shas[a], scores=scores, y={r["id"]: r["y"] for r in rows})), encoding="utf-8")
        print(Path(a).stem, shas[a][:12], len(scores), "asked,", round((time.monotonic() - start) / len(rows) * 1000), "ms each", flush=True)


def old(folder):
    truth = {r["id"]: r["y"] for r in json.loads((HERE / "work/data.json").read_bytes()) if r["src"] == "new"}
    for recipe in fit.RECIPES:
        folds = [json.loads((HERE / f"work/out/{recipe}-{f}.json").read_text(encoding="utf-8")) for f in range(fit.FOLDS)]; final = json.loads((HERE / f"work/out/{recipe}-all.json").read_text(encoding="utf-8"))
        for e in range(fit.EPOCHS):
            got = json.loads((Path(folder) / f"{recipe}-e{e + 1}.old.json").read_text(encoding="utf-8")); fit.require(got["adapter"] == final["epochs"][e]["sha256"], "another adapter")
            held = {i: s for f in folds for i, s in f["epochs"][e]["scores"].items()}; at, hits, false = fit.bar(held, truth, int(.02 * sum(not y for y in truth.values())))
            told = collections.defaultdict(lambda: [0, 0, 0, 0])
            for i, s in got["scores"].items():
                for name in (i.split("/")[0], "K-A all")[:1 + i.startswith("K-A")]: told[name][0 if got["y"][i] else 2] += s > at; told[name][1 if got["y"][i] else 3] += 1
            shift = [got["scores"][i] - s for i, s in final["epochs"][e]["scores"].items()]
            print(f"{recipe} e{e + 1} from {at:.2f}: held out {hits}/{sum(truth.values())} false {false} | INT8 less BF16: mean {sum(shift) / len(shift):+.2f}, most {max(map(abs, shift)):.2f}")
            for name, (h, k, f, p) in sorted(told.items()): print(f"    {name:32s} {h}/{k} false {f}/{p}")


def exam(memory, answers, adapter, bar, line=7):
    home = Path(memory) / "keeping-acceptance-7"; rows = json.loads((home / "K-A7.json").read_text(encoding="utf-8")); got = json.loads(Path(answers).read_text(encoding="utf-8")); scores = got["scores"]
    fit.require(got["adapter"] == adapter, "another adapter"); fit.require(scores.keys() == {r["ref"] for r in rows} and len(rows) == 360, "not every message was asked")
    said = lambda y, k, v: "{}/{}".format(sum(scores[r["ref"]] > float(bar) for r in rows if r["y"] == y and r[k] == v), sum(r["y"] == y for r in rows if r[k] == v))
    flagged = [r for r in rows if scores[r["ref"]] > float(bar)]; false = [r for r in flagged if not r["y"]]
    print(f"hits {len(flagged) - len(false)}/{sum(r['y'] for r in rows)}, false {len(false)}/{sum(not r['y'] for r in rows)}, line {line}:", "over, the user judges" if len(false) > line else "passed; the user's word could only take false ones away")
    for k in ("form", "lang", "kind"): print("   ", k, {v: f"hits {said(1, k, v)} false {said(0, k, v)}" for v in sorted({r[k] for r in rows})})
    if len(false) <= line: return
    rng = random.Random("K-A7 sheet"); told = {i for i, v in json.loads((HERE.parents[2] / "results/keeping-acceptance-20261223/labels.json").read_text(encoding="utf-8")).items() if "user" in v}
    ask = [r for r in false if r["ref"] not in told]; sheet = ask + rng.sample([r for r in rows if not r["y"] and r not in flagged and r["ref"] not in told], len(ask)); rng.shuffle(sheet)
    (home / "false-sheet.md").write_text("# 换一个新对话，你还想让 agent 知道这条消息里的什么吗？只回想要的编号\n\n" + "\n\n".join(f"**{n}.** {r['text']}" for n, r in enumerate(sheet, 1)) + "\n", encoding="utf-8")
    (home / "false-sheet.json").write_text(json.dumps({n: [r["ref"], r in flagged] for n, r in enumerate(sheet, 1)}), encoding="utf-8"); print("sheet:", len(sheet), "messages,", len(false) - len(ask), "of the false ones judged by the user before")


if __name__ == "__main__": dict(pack=pack, ask=ask, old=old, exam=exam)[sys.argv[1]](*sys.argv[2:])
