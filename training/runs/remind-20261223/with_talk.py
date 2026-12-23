"""Does the real conversation before a message help tell whether to remind? On this machine only; prints counts, never text.
    python with_talk.py pack <records folder> <out.json>       here: the 43 reference messages and 150 ordinary ones, alone and with three turns before
    python with_talk.py ask <pack.json> <base> <instinct.py's folder> <adapter>    WSL: the adapter, and the base without it"""
import json, random, re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; CUT = "2026-12-23T13:11:30"  # what existed when the messages were first numbered
TOLD = "The document is a conversation. Judge only the last message from the user; what comes before it is there to understand it by. "


def pack(folder, out):
    import fit_remind as fit, real
    rows, seen = [], set()
    for path in sorted(Path(folder).glob("*/*.jsonl")):
        turns, said, saved = [], "", None
        for line in path.open(encoding="utf-8", errors="replace"):
            if '"user"' not in line and '"text"' not in line and "memory" not in line: continue
            try: x = json.loads(line)
            except ValueError: continue
            if x.get("isSidechain"): continue
            if x.get("type") == "assistant":
                for b in (x.get("message") or {}).get("content") or []:
                    if b.get("type") == "text" and b["text"].strip(): said = b["text"].strip()
                    m = b.get("type") == "tool_use" and b.get("name") in ("Write", "Edit", "MultiEdit") and re.search(r"[\\/]memory[\\/](feedback|user)[-_][^\\/]*\.md$", str((b.get("input") or {}).get("file_path", "")))
                    if m and saved is not None: saved["pref"] = True
            text = real.typed(x) if x.get("type") == "user" else None
            if text is None or (x["timestamp"], text) in seen: continue
            seen.add((x["timestamp"], text))
            if text.startswith("/"): continue
            if said and turns: turns[-1][1] = said
            before = [f"User: {u[-300:]}\nAssistant: {a[-500:]}" for u, a in turns[-3:]]
            saved = dict(at=x["timestamp"], text=text, before="\n\n".join(before), pref=False); rows.append(saved); turns.append([text, ""]); said = ""
    rows = [r for r in rows if r["at"] < CUT]
    old = json.loads((HERE / "work/kept/mixed-e3.bf16.real.json").read_text(encoding="utf-8"))["scores"]; fit.require(len(rows) == sum(re.fullmatch(r"u\d{4}", i) is not None for i in old), "not the messages numbered before")
    for n, r in enumerate(rows): r["id"] = f"u{n:04}"
    stated = json.loads((HERE / "work/repeats.json").read_text())["stated"]; want = {r["id"] for r in rows if r["pref"]} | set(stated); rest = [r for r in rows if r["id"] not in want]
    p = json.loads((HERE / "work/data.json").read_bytes())[0]["prompt"]; mark, end = "<Document>: ", "<|im_end|>\n<|im_start|>assistant\n"; head, tail = p[:p.index(mark) + len(mark)], p[p.rindex(end):]
    talk = head.replace("<Instruct>: ", "<Instruct>: " + TOLD); fit.require(talk != head, "no instruction to add to")
    chosen = [r for r in rows if r["id"] in want] + random.Random(20261224).sample(rest, 150)
    Path(out).write_text(json.dumps([dict(id=r["id"], y=int(r["id"] in want), had=bool(r["before"]), old=old[r["id"]], alone=head + r["text"] + tail, talk=(talk + r["before"] + "\n\nLast message from the user: " + r["text"] + tail) if r["before"] else head + r["text"] + tail) for r in chosen], ensure_ascii=False), encoding="utf-8")
    print("reference", len(want), "ordinary 150 | with talk before", sum(bool(r["before"]) for r in chosen))


def ask(packed, base, sidecar, adapter):
    sys.path.insert(0, sidecar); import instinct, torch
    rows = json.loads(Path(packed).read_text(encoding="utf-8")); instinct._ADAPTERS[instinct._sha(adapter)] = 24; tok, net, yes, no, dev = instinct.judge("instinct-2b-int8", base, adapter)
    for name, on in (("adapter", True), ("base alone", False)):
        for p in net.recall_projections: p.enabled = on
        for form in ("alone", "talk"):
            got = {}
            with torch.inference_mode():
                for r in rows: z = net(**tok(r[form], return_tensors="pt", add_special_tokens=False).to(dev), use_cache=False, logits_to_keep=1).logits[0, -1].float(); got[r["id"]] = (z[yes] - z[no]).item()
            y, n = [got[r["id"]] for r in rows if r["y"]], [got[r["id"]] for r in rows if not r["y"]]; at = sorted(n, reverse=True)[15]; far = max(abs(got[r["id"]] - r["old"]) for r in rows)
            print(f"{name}, {form}: AUC {sum((a > b) + .5 * (a == b) for a in y for b in n) / len(y) / len(n):.3f}, reminding for 15 of 150 ordinary it reminds for {sum(s > at for s in y)}/{len(y)}" + (f"; at 3.00 {sum(s > 3 for s in y)}/{len(y)} and {sum(s > 3 for s in n)}/150" if on else "") + (f"; from the earlier scores at most {far:.2f}" if on and form == "alone" else ""), flush=True)


if __name__ == "__main__": dict(pack=pack, ask=ask)[sys.argv[1]](*sys.argv[2:])
