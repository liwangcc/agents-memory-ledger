"""The user's own messages to Claude Code, from its session records: allowed by the user on 2026-12-23, these records only.
    python real.py extract <records folder> <out.json>   prints counts, never text; the output stays outside the repository
    python real.py report <messages.json> <scores.json> <repeats.json> <scores of the same adapter on the 3080>   the counts PLAN.md asks for"""
import collections, json, re, sys
from pathlib import Path
# what the client or a paste put into a typed message; what is left is what the user typed
PASTE = re.compile(r"<pasted_content[^>]*>.*?</pasted_content[^>]*>|<system-reminder>.*?</system-reminder>|<(command-\w+|local-command-\w+|ide_\w+)>.*?</\1>|\[Image #\d+\]|\[Request interrupted[^\]]*\]", re.S)


def typed(record):
    """The text the user typed in this record, or None when it is not the user's."""
    origin = record.get("origin"); origin = origin.get("kind") if isinstance(origin, dict) else origin
    if record.get("type") != "user" or any(record.get(k) for k in ("isMeta", "isSidechain", "isCompactSummary", "isVisibleInTranscriptOnly")) or origin not in (None, "human"): return None
    content = (record.get("message") or {}).get("content")
    if isinstance(content, list):
        if any(b.get("type") == "tool_result" for b in content): return None
        content = "\n".join(b.get("text", "") for b in content if b.get("type") == "text")
    if not content or origin is None and content.lstrip().startswith(("<", "Caveat:", "[SYSTEM", "This session is being continued")): return None
    return PASTE.sub("", content).strip() or None


def extract(folder, out):
    rows, seen, C = [], set(), collections.Counter()
    for path in sorted(Path(folder).glob("*/*.jsonl")):
        with path.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                if '"user"' not in line: continue
                try: r = json.loads(line)
                except ValueError: C["unreadable line"] += 1; continue
                text = typed(r)
                if text is None: continue
                if (r["timestamp"], text) in seen: C["copied into a resumed session"] += 1; continue  # resuming copies the records
                seen.add((r["timestamp"], text)); C["slash command" if text.startswith("/") else "kept"] += 1
                if not text.startswith("/"): rows.append(dict(id=f"u{len(rows):04}", at=r["timestamp"], session=r["sessionId"], project=path.parent.name, text=text))
    rows.sort(key=lambda r: r["at"]); Path(out).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    n = sorted(len(r["text"]) for r in rows)
    print(dict(C), "| sessions", len({r["session"] for r in rows}), "|", rows[0]["at"][:10], "to", rows[-1]["at"][:10])
    print("characters: half under", n[len(n) // 2], "| 90% under", n[len(n) * 9 // 10], "| longest", n[-1], "| over 400:", sum(x > 400 for x in n), "| exact repeats", len(rows) - len({r["text"] for r in rows}))
    print(collections.Counter(r["project"] for r in rows).most_common(6))


def report(messages, scores, repeats, remote, bar=3.0):
    load = lambda p: json.loads(Path(p).read_text(encoding="utf-8")); rows, got, rep, far = load(messages), load(scores)["scores"], load(repeats), load(remote)["scores"]
    both = [i for i in far if i in got]; print("same questions on the 3080:", len(both), "largest gap", max(abs(far[i] - got[i]) for i in both), "| other side of the bar", sum((far[i] > bar) != (got[i] > bar) for i in both))
    on = {r["id"]: got[r["id"]] > bar for r in rows}; rate = lambda rs, f: f"{sum(map(f, rs))}/{len(rs)} = {100 * sum(map(f, rs)) / max(1, len(rs)):.1f} in 100"
    print("reminds:", rate(rows, lambda r: on[r["id"]]), "| the old word list:", rate(rows, lambda r: r["words"]))
    for low, high in ((0, 20), (20, 60), (60, 150), (150, 400), (400, 10 ** 9)): print(f"    {low} to {high} characters:", rate([r for r in rows if low <= len(r["text"]) < high], lambda r: on[r["id"]]))
    per = collections.Counter(r["session"] for r in rows if on[r["id"]]); print("sessions with a reminder", len(per), "of", len({r["session"] for r in rows}), "| most in one", max(per.values(), default=0))
    for name in ("stated", "asked_again"): print("said again later,", name + ":", rate(list(rep[name]), lambda i: on[i]), "| word list", sum(r["words"] for r in rows if r["id"] in rep[name]), "| missed", [(i, got[i]) for i in rep[name] if not on[i]])
    pref = [r for r in rows if any(re.match(r"(feedback|user)[-_]", s) for s in r["saved"])]; print("Claude then saved a preference:", rate(pref, lambda r: on[r["id"]]), "| word list", sum(r["words"] for r in pref))
    for at in (0, 1, 2, 3, 4, 5, 6): print(f"    bar {at}: {100 * sum(got[r['id']] > at for r in rows) / len(rows):.1f} in 100, said again {sum(got[i] > at for i in rep['stated'])}/{len(rep['stated'])}, preference saved {sum(got[r['id']] > at for r in pref)}/{len(pref)}")


if __name__ == "__main__":
    human = dict(type="user", timestamp="t", message=dict(content="改一下 <pasted_content id=\"1\">长日志</pasted_content id=\"1\">"), origin=dict(kind="human"))
    assert typed(human) == "改一下" and typed(human | dict(isMeta=True)) is None and typed(human | dict(origin=dict(kind="peer"))) is None and typed(human | dict(message=dict(content=[dict(type="tool_result")]))) is None
    dict(extract=extract, report=report)[sys.argv[1]](*sys.argv[2:])
