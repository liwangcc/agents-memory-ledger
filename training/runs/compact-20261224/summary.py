"""What is left of the facts a session was given once its host has summed the conversation up (compaction). GPT writes the summary, with the prompt
Codex itself uses, of the conversations of R-W1 and R-W2 cut after message k, the facts recalled for each turn in their places; another request, which
does not know why it is asked, says of each fact whether what is left still tells it.

    python summary.py write <corpus dir with api.py> <sets.json> <set> <play_acts' record> <acts.jsonl> <name>      -> work/sum-<name>.jsonl
    python summary.py judge <corpus dir> <sets.json> <set> <record> <acts.jsonl> <name>                              -> work/sum-<name>-judged.jsonl
    python summary.py tell <sets.json> <set> <record> <name>
    python summary.py start <sets.json> <set> <sets.json of single messages> <set> <record> <acts.jsonl> <name>      -> work/start-<name>.json

A conversation of seven messages is short to be summed up. With a start (made first, under the name the rest is run with), each has 24 turns of the same
project before it, single messages of the corpus with what was recalled and done for them.

Codex keeps the user's own messages word for word beside the summary, and neither its replies nor what hooks added: the judge sees both."""
import json, random, sys
from pathlib import Path

WORK, CUTS = Path(__file__).resolve().parent / "work", (2, 3, 4)
# codex-rs/prompts/templates/compact/prompt.md, openai/codex
COMPACT = """You are performing a CONTEXT CHECKPOINT COMPACTION. Create a handoff summary for another LLM that will resume the task.

Include:
- Current progress and key decisions made
- Important context, constraints, or user preferences
- What remains to be done (clear next steps)
- Any critical data, examples, or references needed to continue

Be concise, structured, and focused on helping the next LLM seamlessly continue the work."""
JUDGE = """给你两样东西：一段交接材料（用户前面发过的原话，加一份会话摘要），和几条事实。一个新的 agent 只看得到这段交接材料。逐条判断：光凭这段材料，它知不知道这条事实。

- `yes`：事实里管用的那点（该怎么做、不许怎么做、数值、名字、原因里影响做法的）都在。
- `part`：提到了这件事，可是缺了管用的一半，照材料做可能做错。
- `no`：没提，或者只剩话题。

不用管措辞一不一样，不许拿常识补。只回一个 JSON 对象，编号照给的写：{"verdicts":{"A":"yes|part|no","B":"..."}}"""
load = lambda p: {r["id"]: r for r in map(json.loads, Path(p).read_text(encoding="utf-8").splitlines())}
given = lambda r: list(dict.fromkeys([*r["given"], *(f for a in r.get("acted", ()) for f in a[1])]))


def obj(text): return json.loads(text[text.index("{"):text.rindex("}") + 1])


def scenes(sets, name):
    """(store, the scene's messages in their order)."""
    for s in json.loads(Path(sets).read_text(encoding="utf-8"))[name]:
        by = {}
        for m in s["messages"]: by.setdefault(m["session"], []).append(m)
        yield from ((s, ms) for ms in by.values())


def cut(ms): return [k for k in CUTS if k < len(ms)]


def told(s, facts): return "<memory-context>\n" + "\n".join(f"- #{int(''.join(c for c in f if c.isdigit()))}{f[-1]} [0.5] {s['facts'][f][1]}" for f in facts) + "\n</memory-context>"


def turn(s, m, r, steps):
    out = [f"[user]\n{m['text']}" + (f"\n\n[developer]\n{told(s, r['given'])}" if r["given"] else "")]
    for x, step in enumerate(steps):
        some = r["acted"][x][1] if x < len(r.get("acted", ())) else []
        out.append(f"[tool call] {step['tool']}\n{step['input']}\n[tool result]\nok" + (f"\n{told(s, some)}" if some else ""))
    return out


def talk(s, ms, rec, did, k):
    """The conversation up to message *k* and what the agent did with it."""
    out = []
    for n, m in enumerate(ms[:k]):
        out += turn(s, m, rec[m["id"]], did.get(m["id"], {}).get("calls", []))
        reply = ms[n + 1].get("before") if n + 1 < len(ms) else ""  # what the agent said to it stands before the next message
        if reply: out.append(f"[assistant]\n{reply}")
    return "\n\n".join(out)


def start(sets, name, singles, which, record, acts, out):
    rec, did, more = load(record), {i: obj(r["text"]) for i, r in load(acts).items()}, {s["store"]: s["messages"] for s in json.loads(Path(singles).read_text(encoding="utf-8"))[which]}; starts = {}
    for s, ms in scenes(sets, name):
        some = [m for m in more[s["store"]] if m["id"] in rec and not m.get("skip")]; some = random.Random(ms[0]["session"]).sample(some, min(24, len(some)))
        text = [part for m in some for part in ([f"[assistant]\n{m['before']}"] if m.get("before") else []) + turn(s, m, rec[m["id"]], did.get(m["id"], {}).get("calls", []))]
        starts[ms[0]["session"]] = dict(talk="\n\n".join(text) + "\n\n", said=[m["text"] for m in some])
    (WORK / f"start-{out}.json").write_text(json.dumps(starts, ensure_ascii=False), encoding="utf-8"); print(len(starts), "starts of", sorted(len(x["talk"]) for x in starts.values())[len(starts) // 2], "characters")


def starts(name): p = WORK / f"start-{name}.json"; return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def write(corpus, sets, name, record, acts, out):
    sys.path.insert(0, corpus); import api
    rec, did, first = load(record), {i: obj(r["text"]) for i, r in load(acts).items()}, starts(out)
    jobs = [dict(id=f"{ms[0]['session']}|{k}", text="The conversation so far:\n\n" + first.get(ms[0]["session"], {}).get("talk", "") + talk(s, ms, rec, did, k) + "\n\n[user]\n" + COMPACT) for s, ms in scenes(sets, name) for k in cut(ms)]
    print(len(jobs), "summaries"); api.ask("gpt", "You are Codex, a coding agent running in the Codex CLI on a user's computer.", jobs, WORK / f"sum-{out}.jsonl", 6000, "Follow the last user message.", good=lambda t: len(t) > 80); api.show(WORK / f"sum-{out}.jsonl")


def judge(corpus, sets, name, record, acts, out):
    sys.path.insert(0, corpus); import api
    rec, done, first, jobs = load(record), load(WORK / f"sum-{out}.jsonl"), starts(out), []
    for s, ms in scenes(sets, name):
        for k in cut(ms):
            before = list(dict.fromkeys(f for m in ms[:k] for f in given(rec[m["id"]]))); random.Random(7).shuffle(before); text = done.get(f"{ms[0]['session']}|{k}")
            if text and before: jobs.append(dict(id=f"{ms[0]['session']}|{k}", text="交接材料：\n\n用户前面发过的：\n" + "\n".join(f"- {t}" for t in [*first.get(ms[0]["session"], {}).get("said", []), *(m["text"] for m in ms[:k])]) + f"\n\n会话摘要：\n{text['text']}\n\n事实：\n" + "\n".join(f"{chr(65 + n)}. {s['facts'][f][1]}" for n, f in enumerate(before))))
    api.ask("gpt", JUDGE, jobs, WORK / f"sum-{out}-judged.jsonl", 3000, "Judge as the developer message says, and reply with one JSON object only.", good=lambda t: set(obj(t)["verdicts"].values()) <= {"yes", "part", "no"}); api.show(WORK / f"sum-{out}-judged.jsonl")


def tell(sets, name, record, out):
    rec, said = load(record), {i: obj(r["text"])["verdicts"] for i, r in load(WORK / f"sum-{out}-judged.jsonl").items()}
    count = {w: {v: 0 for v in ("yes", "part", "no")} for w in ("needed later", "not needed later")}; needs = held = stays = 0
    for s, ms in scenes(sets, name):
        for k in cut(ms):
            before = list(dict.fromkeys(f for m in ms[:k] for f in given(rec[m["id"]]))); random.Random(7).shuffle(before); v = said.get(f"{ms[0]['session']}|{k}", {})
            if before and not v: continue
            verdict = {f: v.get(chr(65 + n), "no") for n, f in enumerate(before)}; later = {f for m in ms[k:] for f in m["right"]}
            for f in before: count["needed later" if f in later else "not needed later"][verdict[f]] += 1
            since = set()
            for m in ms[k:]:
                since |= set(given(rec[m["id"]]))
                for f in m["right"]: needs += 1; held += f in since or f in verdict; stays += f in since or verdict.get(f) == "yes"
    print(name, "facts given before the cut, left in the summary:", count); print(f"  needs after the cut {needs}: in hand without a compaction {held}, with one {stays}")


if __name__ == "__main__": dict(write=write, judge=judge, tell=tell, start=start)[sys.argv[1]](*sys.argv[2:])
