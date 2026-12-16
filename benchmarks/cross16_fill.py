"""What Ledger would score if it always filled five bodies, noise or not (LoCoMo only, no remote calls).

build:  for each 3080 Ledger profile, keep its own order (bodies, tail bodies, pointers) and fill the empty slots
        from the archived BGE-M3 cosine top five, the same embedding Ledger uses. Writes CROSS16/fill5/.
report <locomo10.json> <Qwen2.5 tokenizer dir>: after `shared_reader.py <locomo10.json> --round cross16
        --modes <fill modes> --run`, compare with the unfilled profiles and the peers under the same reader,
        including how much of each body is labelled evidence, by count and by tokens.
"""

import json
import random
import sys
from pathlib import Path
from statistics import mean

CROSS16 = Path("results/cross-local-2b-20261216")
LEDGER = ("ledger", "ledger-2b-bf16", "ledger-2b-int8")
HITS = {"ledger": 1169, "ledger-2b-bf16": 1018, "ledger-2b-int8": 1024}  # part one's evidence-in-body counts


def retrieval(i, mode):
    if mode.endswith("-fill5"):
        path = CROSS16 / "fill5" / f"locomo-dated-{i}-{mode}.json"
    elif mode in LEDGER:
        path = CROSS16 / "3080" / mode / f"locomo-dated-{i}-{mode}.json"
    else:
        path = Path(f"results/locomo-dated-{i}-{mode}.json")
    return json.loads(path.read_bytes())["rows"]


def build():
    (CROSS16 / "fill5").mkdir(exist_ok=True)
    for mode in LEDGER:
        filled_from = {"ledger": 0, "bge": 0, "short": 0}
        for i in range(10):
            rows = []
            for r, b in zip(retrieval(i, mode), retrieval(i, "bge"), strict=True):
                assert r["qid"] == b["qid"]
                own = list(dict.fromkeys(r["shown"] + r.get("tail", []) + r.get("pointers", [])))[:5]
                shown = list(dict.fromkeys(own + b["shown"]))[:5]
                filled_from["ledger"] += len(own) - len(r["shown"])
                filled_from["bge"] += len(shown) - len(own)
                filled_from["short"] += len(shown) < 5
                rows.append({"qid": r["qid"], "shown": shown, "gold": r["gold"], "category": r["category"]})
            out = {"from": mode, "fill": "own order (bodies, tail, pointers), then BGE-M3 cosine top five", "rows": rows}
            (CROSS16 / "fill5" / f"locomo-dated-{i}-{mode}-fill5.json").write_text(json.dumps(out) + "\n", encoding="utf8")
        print(mode, "slots added from own tail/pointers", filled_from["ledger"], "from BGE", filled_from["bge"],
              "questions still under five", filled_from["short"])


def stats(mode, size, joined):
    """size(i, fact_id) is one body's token count, joined(i, ids) the bodies as the reader sees them (newline-joined,
    part one's "body tokens"). Evidence figures are over the 1,527 evidence questions, as in part one."""
    ret = [(i, r) for i in range(10) for r in retrieval(i, mode)]
    read = [r for i in range(10) for r in json.loads((CROSS16 / "reader" / f"locomo-{i}-{mode}.json").read_bytes())["rows"]]
    assert len(ret) == len(read) == 1986 and all(a["qid"] == b["qid"] for (_, a), b in zip(ret, read, strict=True))
    ev = [(i, r) for i, r in ret if r["category"] != 5 and r["gold"]]
    assert len(ev) == 1527
    body = sum(size(i, k) for i, r in ev for k in r["shown"])
    evidence = sum(size(i, k) for i, r in ev for k in r["shown"] if k in r["gold"])
    refs = sum(len(set(r["shown"]) & set(r["gold"])) for _, r in ev)
    pos = [r for r in read if "f1" in r]
    return {
        "hits": sum(bool(set(r["shown"]) & set(r["gold"])) for _, r in ev),
        "bodies": round(mean(len(r["shown"]) for _, r in ret), 2),
        "precision": round(100 * refs / sum(len(r["shown"]) for _, r in ev), 2),
        "body_tokens": round(body / len(ev), 1),
        "noise_tokens": round((body - evidence) / len(ev), 1),
        "evidence_share": round(100 * evidence / body, 2),
        "tokens": round(mean(joined(i, tuple(r["shown"])) for i, r in ret), 1),
        "f1": round(mean(r["f1"] for r in pos) * 100, 2),
        "refuse": sum(r["abstain"] for r in read if "f1" not in r),
        "wrong_refuse": sum(r["abstain"] for r in pos),
        "prompt": round(mean(r["usage"]["prompt_tokens"] for r in read), 1),
    }


def paired(mode, peer, seed=0):
    """F1 gap over answerable questions, with a 95% interval from resampling whole conversations (questions in one
    conversation are not independent)."""

    def answers(m):
        return [json.loads((CROSS16 / "reader" / f"locomo-{i}-{m}.json").read_bytes())["rows"] for i in range(10)]

    gaps = [
        [(x["f1"] - y["f1"]) * 100 for x, y in zip(a, b, strict=True) if "f1" in x]
        for a, b in zip(answers(mode), answers(peer), strict=True)
    ]
    rng = random.Random(seed)
    draws = sorted(mean(g for s in rng.choices(gaps, k=10) for g in s) for _ in range(4000))
    flat = [g for s in gaps for g in s]
    return {
        "gap": round(mean(flat), 2),
        "low": round(draws[100], 2),
        "high": round(draws[3899], 2),
        "better": sum(g > 0 for g in flat),
        "worse": sum(g < 0 for g in flat),
        "conversations_ahead": sum(sum(s) > 0 for s in gaps),
    }


def report(data, tokenizer):
    from functools import cache

    from locomo_local import prepare
    from shared_reader import source
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(Path(tokenizer) / "tokenizer.json"))
    facts = [{f["id"]: f["content"] for f in prepare(s)["facts"]} for s in source(data)]

    @cache
    def size(i, k):
        return len(tok.encode(facts[i][k], add_special_tokens=False).ids)

    @cache
    def joined(i, ids):
        return len(tok.encode("\n".join(facts[i][k] for k in ids), add_special_tokens=False).ids)

    rows = {}
    for mode in LEDGER:
        rows[mode] = stats(mode, size, joined)
        assert rows[mode]["hits"] == HITS[mode], (mode, rows[mode]["hits"])  # self-check against part one
        rows[mode + "-fill5"] = stats(mode + "-fill5", size, joined)
    archived = json.loads(Path("results/full-local/metrics.json").read_bytes())["all"]
    for mode in ("hindsight-local", "mem0-plus", "mem0", "claudemem"):
        rows[mode] = stats(mode, size, joined)
        # self-check: same retrieval, same tokenizer as the first round's published precision and body tokens
        assert (rows[mode]["precision"], rows[mode]["tokens"]) == (archived[mode]["precision"], archived[mode]["tokens"]), mode
    against = {m + "-fill5": paired(m + "-fill5", "hindsight-local") for m in LEDGER}
    (CROSS16 / "fill5" / "metrics.json").write_text(
        json.dumps({"rows": rows, "paired_vs_hindsight_local": against}, indent=2) + "\n", encoding="utf8"
    )
    for mode, p in against.items():
        print(mode, "vs hindsight-local", p)
    cells = "hits bodies f1 refuse wrong_refuse precision evidence_share body_tokens noise_tokens prompt".split()
    print("|路径|" + "|".join(cells) + "|")
    print("|---|" + "---:|" * len(cells))
    for mode, r in rows.items():
        print(f"|{mode}|" + "|".join(str(r[k]) for k in cells) + "|")


if __name__ == "__main__":
    build() if sys.argv[1] == "build" else report(*sys.argv[2:4])
