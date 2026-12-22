"""score.py <easy|hard> <answers.json>...: what each change left of the old, told of the change, or lost. Prints the texts with a fault."""
import json, sys
import re
from cases import CASES as EASY
from hard import HARD
CASES = {"easy": EASY, "hard": HARD}
STORY = re.compile(r"已(?:经)?(?:改|换|合并|迁|搬|替换|升级|停|取消|重新|更新|退)|没有|无 ?[A-Z] ?盘|改为|改成|换成|换为|搬到|迁到|迁至|不再|原来|原先|原为|之前|此前|以前|旧|替代|取代|而非|而不是|不是|代替|"
                   r"no longer|instead of|previous|former|\bold\b|replac|merged|migrat|moved|switched|changed|dropped|fell through|used to|rather than|\bnot\b[^.;]{0,30}(?:any ?more|any longer)|there is no|\(no ", re.I)
def texts(calls):
    return [c.get("content") or "" for c in calls if c.get("action") in ("change", "correct", "add", "standing")]
if __name__ == "__main__":
    for path in sys.argv[2:]:
        raw = open(path, encoding="utf-8").read(); got = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
        n = dict(state=0, old=0, story=0, dirty=0, lost=0, negation=0, neg_lost=0, chars=0, none=0); show = []
        for c in CASES[sys.argv[1]]:
            calls = got.get(c["id"], []); text = " ".join(texts(calls)); state = c["kind"] == "state"
            if not text: n["none"] += 1; show.append((c["id"], "no text", calls)); continue
            left = [o for o in c["old"] if re.search(o, text)]; story = [m.group() for m in STORY.finditer(text) if text[m.start():m.end() + 2] not in c["fact"]] if state else []  # not what the fact said already
            gone = [k for k in c["keep"] if not re.search(k, text)]
            n["state" if state else "negation"] += 1; n["chars"] += len(text)
            if state: n["old"] += bool(left); n["story"] += bool(story); n["dirty"] += bool(left or story); n["lost"] += bool(gone)
            else: n["neg_lost"] += bool(gone)
            if left or story or gone: show.append((c["id"], dict(old=left, story=story, lost=gone), text))
        print(f"\n{path}: state {n['state']}: old words left {n['old']}, change told {n['story']}, either {n['dirty']}, something lost {n['lost']} | "
              f"negation {n['negation']}: lost {n['neg_lost']} | no text {n['none']} | mean chars {n['chars'] / max(1, n['state'] + n['negation']):.0f}")
        for row in show: print("  ", *row)
