"""Which queries one user message is looked up with: the whole message, its sentences, or either with the empty
words taken out. Standard library only; `python rules.py` runs the self-check.

A clause is filler when nothing is left of it once the words of EMPTY are removed: no list of whole phrases, so a
remark is caught by what it lacks, not by having been seen before. A message that is all filler stays as it is.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "teacher-20261220"))
from longfact import joined, split as _split  # noqa: E402

LIMIT, PIECES = 500, 8  # judged_recall.MAX_QUERY_CHARS; shortcut: at most 8 pieces, neighbours joined beyond that
TAIL = re.compile(r"(?:[吗嘛么呢吧啊呀哦噢喔哈啦呗哇诶欸嗯呃了哟咯嘞]|来着|的说|(?<=[a-z ])(?:right|huh|eh|lol|haha|please|pls|thanks|thx|ok|okay))+$", re.I)
HEAD = re.compile(r"^(?:(?:嗯+|呃+|额+|哎+呀?|唉+|诶+|欸+|喂+|哈+|啊+|哦+|噢+|那个|就是说?|话说|对了|是这样)[\s,，、…~]*|"
                  r"(?:um+|uh+|er+|hmm+|hey|hi|oh|ah|so|well|ok|okay|right|like|yo|btw|by the way)\b[\s,、…~]*)+", re.I)
_ZH = """你 您 我 咱 俺 咱们 我们 他 它 自己 这 那 哪 这个 那个 这些 那些 这样 那样 这么 那么 怎么 什么 啥 这会儿 这儿 那儿 这里 那里 这边 那边
还 也 都 就 又 才 再 先 很 太 好 挺 真 真的 真是 有点 有点儿 点儿 特别 实在 突然 一时 一下子 一下 下 一会 一会儿 会儿 半天 马上 赶紧 赶快 快 快点 尽快 现在 刚 刚才 刚刚 之前 以前
上次 上回 前面 前几天 那天 早就 老是 总是 一直 又是 已经 其实 反正 总之 因为 所以 不过 但是 但 可是 然后 而且 如果 要是 的话 只是 就是 就 是 不是 不 没 没有 别 别急 不用 不要
有 在 到 给 跟 和 对 把 被 让 从 向 为 为了 的 地 得 着 了 过 吗 嘛 么 呢 吧 啊 呀 哦 噢 喔 哈 啦 呗 哇 诶 欸 嗯 呃 哎 唉 哟 咯 喂 来着 哈哈 嘿嘿 呵呵
记得 记不记得 记不得 记性 记不住 记不清 记不清楚 想不起来 想不起 想起来 想起 想 想想 想到 忘 忘记 忘了 忘掉 印象 知道 知不知道 清楚 晓得 召回 回忆 翻 翻翻 找 找找 查 查查 查一下 看 看看 看下 问 问问 问下 问题 请问 请教 请
说 说说 说过 讲 讲过 讲讲 提 提过 聊 聊过 告诉 告诉过 回答 回复 回 答 直接 随便 随口 顺便 顺口 简单 详细 认真 仔细 能 能不能 可以 可不可以 可 会 会不会 行 行不行 得 要 需要 应该 应当 觉得 感觉 估计 大概 可能 好像 确认 确定 核对
帮 帮忙 帮帮忙 帮个忙 麻烦 辛苦 谢 谢谢 多谢 感谢 拜托 求 求求 不好意思 抱歉 打扰 打搅 客气 着急 急 急用 等 等着 等你 在线等 慢慢 慢慢来 不急 不着急 脑子 脑袋 嘴 来 去 起来 出来 一 个 句 遍 次 点 声 事 事儿 话 东西 情况 时候 吧 上 里 啰嗦 废话 多嘴 你好 您好 在吗 哈喽 嗨 早 辛苦了 靠你了 又 多 少 人 助手 老 害 嘞 烦 嫌 吵 随时 有空 空 不用 正事 接着 长话短说 走神 惦记 心里 铺垫 将就 见谅""".split()
_EN = """i you we me my your it its he she they them this that these those here there a an the of to for in on at with from about by as and or but so
if then than because just only really very quite too also again still already now right soon quick quickly fast asap please pls thanks thank thx cheers sorry hey hi hello ok okay well um uh hmm oh ah
do does did done am is are was were be been being have has had can could will would should shall may might must don t dont doesn didn isn can't cant won s re ve ll d m not no yes yeah yep
remember recall remind forgot forget forgotten know tell told say said saying mention mentioned mentioning talk talked ask asked asking question answer look looking check find see think thought guess believe mean
help helping need needed want wanted wondering wonder let lets give get got take time times minute second moment sec bit little lot thing things something anything stuff way kind sort
before earlier previously ago last other day once always keep keeps hate bother bothering bug rush hurry waiting wait appreciate appreciated great good much many more any some out up down off over back
what how when where who which head mind brain memory blank blanking slipped slip sure honestly actually basically anyway btw lol haha like nothing big deal going go come came double silly dumb
whenever moment feel like hope pretty point short long simple brief judge blame lifesaver million favor favour next separately unrelated random curious mush total today""".split()
_CJK = sorted(set(_ZH), key=len, reverse=True)
_EMPTY_ZH = re.compile("|".join(map(re.escape, _CJK)))
_EMPTY_EN = set(_EN)
ENDS = "。！？!?；;.\n"


def split(text, marks):
    """longfact.split, which wants a space after an ASCII comma or full stop: Chinese typed with them has none."""
    return _split(re.sub("(?<=[\u4e00-\u9fff]),|,(?=[\u4e00-\u9fff])", "，", text), marks)


def _bare(clause):
    return clause.strip(" \t\n，,。.！!？?；;、~～…—-:：)）(（😂😅🙏")


def filler(clause):
    text = _bare(clause).lower().replace("’", "'")
    if re.search("[\u4e00-\u9fff]", text):
        # Longest word first, left to right; two characters left over are enough to mean something.
        left = re.sub(r"[\W_]", "", _EMPTY_ZH.sub("", text))
        return len(left) < 2 and not re.search(r"\d", left)
    return all(w in _EMPTY_EN for w in re.findall(r"[a-z]+|\d+", text))


def particles(message):
    """The message without interjections at the head of a sentence and particles at the end of a clause."""
    out = []
    for sentence in split(message, ENDS):
        for c in split(sentence, "，,"):
            body = c.rstrip(" ，,。.！!？?；;、~～…")
            end = c[len(body):].strip()
            kept = TAIL.sub("", HEAD.sub("", body)).rstrip(" ，,、~～…")
            if kept:
                out.append(kept + end)
    text = " ".join(out) if message.isascii() else "".join(out)
    return text.rstrip(" ，,") or message


def unfilled(message):
    """The message without its filler clauses."""
    kept = [c for s in split(message, ENDS) for c in split(s, "，,") if not filler(c)]
    return (" ".join(kept) if message.isascii() else "".join(kept)).rstrip(" ，,") or message


def ends(text, limit=LIMIT, gap="\n…\n"):
    """user_input.ends, what the product cuts a long message with."""
    if len(text) <= limit:
        return text
    left = (limit - len(gap)) // 2
    return text[:left].rstrip() + gap + text[-(limit - len(gap) - left):].lstrip()


def sentences(message):
    parts = [ends(p) for p in joined(split(message, ENDS), 4)]
    while len(parts) > PIECES:
        at = min(range(len(parts) - 1), key=lambda i: len(parts[i]) + len(parts[i + 1]))
        parts[at:at + 2] = [ends(parts[at] + " " + parts[at + 1])]
    return parts


def ways(message):
    """{way: queries}; a fact's reading under a way is its best over the queries."""
    clean = particles(unfilled(message))
    whole = ends(message)
    unique = lambda *queries: list(dict.fromkeys(queries))
    return {"whole": [whole],
            "particles off": [ends(particles(message))],
            "filler off": [ends(unfilled(message))],
            "both off": [ends(clean)],
            "whole + sentences": unique(whole, *sentences(message)),
            "whole + both off": unique(whole, ends(clean)),
            "both off + its sentences": unique(ends(clean), *sentences(clean)),
            "whole + both off + its sentences": unique(whole, ends(clean), *sentences(clean))}


def selftest():
    assert ways("另一台3080ssh主机,这样能召回吗")["both off"] == ["另一台3080ssh主机"]
    for remark in ("你还记得吗", "帮我看一下", "谢谢啦", "先别急着回答", "do you still remember", "thanks!"):
        assert filler(remark), remark
    for clause in ("押金多少钱", "周五前交", "退房了", "the red folder", "帮我订机票", "3080", "不能吃花生"):
        assert not filler(clause), clause
    assert particles("嗯，他换工作了吗？") == "他换工作？"
    assert unfilled("你还记得吗") == "你还记得吗"  # all filler: left alone
    assert len(ends("字" * 2000)) == LIMIT and len(sentences("这是一句完整的话。" * 40)) == PIECES
    print("selftest passed")


if __name__ == "__main__":
    selftest()
