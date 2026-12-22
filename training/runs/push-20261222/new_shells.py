"""New long messages for the acceptance run, by a writer told nothing of the cut, of the older shells or of the facts. Python with
requests; PYTHONPATH=src;benchmarks.   new_shells.py    -> shells-accept.json; prints counts only"""
import json, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
H = Path(__file__).resolve().parent; ROOT = H.parents[2]; sys.path.insert(0, str(ROOT / "training/recall/pairs-20261222"))
import blind, shared_reader as sr
WANT = {"zh": dict(request=(24, 12, 14, 60), long=(24, 6, 110, 260), over500=(12, 3, 560, 900)), "en": dict(request=(12, 12, 28, 130), long=(12, 6, 260, 480), over500=(9, 3, 850, 1400))}  # how many, how many a call, shortest, longest
SAY = {"zh": "你在替一个产品写测试用的聊天消息。每条是一个普通人发给 AI 助手的一整条消息，里面有一处写着 {Q}，到时候会换成他真正想问的那句话。{Q} 以外的话由你写。\n要求：{what}\n每条写 {low} 到 {high} 个字。{Q} 恰好出现一次，位置要有变化：有的在开头、有的在中间、有的在末尾；前后接得上，换成任何一句问话都通顺。{Q} 以外的内容和工作规定、公司制度、个人习惯都无关，也别去猜 {Q} 问的是什么。每条的人物、场合、语气、标点习惯都不一样，像真人随手打的，不要工整。\n写 {n} 条。只输出一个 JSON 数组，每一项是一条消息的字符串。",
       "en": "You are writing test chat messages for a product. Each one is a whole message an ordinary person sends to an AI assistant, and in one place it says {Q}, which will be replaced by the question they really want answered. You write everything around {Q}.\nWhat is needed: {what}\nEach message is {low} to {high} characters long. {Q} appears exactly once, in different places: at the start of some, in the middle of others, at the end of others; it has to read naturally whatever question is put there. Nothing around {Q} is about work rules, company policy or personal habits, and nothing guesses what {Q} asks. People, occasions, tone and punctuation differ from one message to the next, typed by real people, not tidy.\nWrite {n} of them. Output only a JSON array of strings, one message each."}
WHAT = {"zh": dict(request="除了 {Q}，消息里还顺带请助手做另一件毫不相干的小事。", long="{Q} 夹在一段闲聊里，前后有好几句别的话。", over500="{Q} 夹在一大段唠叨里，说的都是最近的琐事。"),
        "en": dict(request="besides {Q}, the message also asks the assistant for one small, entirely unrelated thing.", long="{Q} sits in a stretch of small talk with several other sentences around it.", over500="{Q} sits in one long ramble about what has been going on lately.")}
def one(job):
    lang, kind, n = job; _, _, low, high = WANT[lang][kind]
    if not hasattr(sr.thread, "client"): sr.thread.client = blind.Patient()
    text = SAY[lang]
    for k, v in dict(what=WHAT[lang][kind], low=low, high=high, n=n).items(): text = text.replace("{" + k + "}", str(v))
    got = sr.answer(text, extra=dict(blind.audit.pilot.HIGH, temperature=1, max_tokens=24000)); at = got["answer"]; rows = json.loads(at[at.find("["):at.rindex("]") + 1])
    return lang, kind, [r.strip() for r in rows if isinstance(r, str) and r.count("{Q}") == 1 and low * .85 <= len(r) <= high * 1.25 and (lang == "zh") == bool(re.search("[\u4e00-\u9fff]", r))], got["usage"]
def main():
    out = H / "shells-accept.json"; assert not out.exists(); sr.SYSTEM, sr.MODEL = "You write what you are asked for, in the language of the request.", blind.audit.pilot.MODEL; have = {l: {k: [] for k in WANT[l]} for l in WANT}; used = 0
    for _ in range(3):
        jobs = [(l, k, WANT[l][k][1]) for l in WANT for k in WANT[l] for _ in range(-(-(WANT[l][k][0] - len(have[l][k])) // WANT[l][k][1]))]
        with ThreadPoolExecutor(16) as pool:
            for l, k, rows, u in pool.map(one, jobs): have[l][k] = list(dict.fromkeys(have[l][k] + rows))[:WANT[l][k][0]]; used += sum(u.values())
    out.write_text(json.dumps(have, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"); print({l: {k: (len(v), "slot start/middle/end", [sum(a <= f.index("{Q}") / max(1, len(f) - 3) < b for f in v) for a, b in ((0, .15), (.15, .8), (.8, 1.01))]) for k, v in x.items()} for l, x in have.items()}, "tokens", used)
if __name__ == "__main__": main()
