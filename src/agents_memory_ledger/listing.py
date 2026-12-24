"""What the daily review lists, laid out for the person who decides. The agent that did the review gives its choices in
a plain form (daily.py has it); here each one is checked against the store and the user's own messages, laid out the
same way whatever the model, and kept, so that "store 1 3", said to any connected agent, is enough.

    show(memory, answer, words)     the text for the chat, and a page where that text would be long: what a fact says
                                    now and what it would say, joined by a line, one item at a time, the reply ready to copy
    picked(data_dir, message)       what an agent is told when the user's message picks from a list: one call to make
    directive, calls                what the user is asked before that call runs, once for all of it, and what it does

An item is thrown away when its quote is in none of the user's messages, when it names a fact that is not there, or
when the memory would refuse it. The lists are in reviews/ in the data directory for KEEP_DAYS, on this machine only."""
from __future__ import annotations

import copy
import datetime
import html
import json
import re
from pathlib import Path

from . import host

ACTION = "picked"  # fact_store's action that does what the user picked; its query is their reply, word for word
FOLDER = "reviews"
MARK = "[Ledger list]"
SILENT = "[SILENT]"  # what Hermes takes for nothing to say
KEEP_DAYS = 30
_ASKED = 120  # characters of one item in the question before it is done: the user has read it whole on the page
ANSWER_DAYS = 3  # how long a reply that names no list means the latest
IN_CHAT = 3  # items the chat shows whole; with more, or any that changes a stored fact, there is a page too
FROM_TALKS, FROM_FACTS = 5, 8  # at most, as the review's text says
_IDS = {"add": (0, 0), "standing": (0, 0), "rewrite": (1, 1), "merge": (2, 9), "split": (1, 1), "end": (1, 1)}
_FIELD = re.compile(r"^[\s>*#`-]*(item|title|text|keywords|said|why)[*`\s]*[:：]\s*(.*)$", re.I)
_CJK = re.compile(r"[\u3400-\u9fff]")

ZH = {
    "lang": "zh-CN", "head": "记忆清单",
    "add": "新增", "standing": "新增到常驻记忆", "rewrite": "更新", "merge": "合并", "same": "去重",
    "split": "拆分", "end": "删除", "said": "用户说的", "text": "记下", "now": "原来", "then": "更新为", "gone": "现在",
    "why": "理由", "keywords": "关键词", "no_keywords": "没有", "file": "附件", "plain": "只存这一句。每次对话开头直接给所有 agent 看，不靠召回，所以没有标题和关键词。",
    "edit": "改文字", "becomes": "改成：", "no_file": "没有附件", "same_file": "没有改动",
    "has_file": "附件没有改动", "first_file": "附件没有改动，跟着第 1 条", "since": "{} 存入", "how": "一共 {} 条。点一下选中，再点一下取消，不选的不动。", "pick": "点一下选中", "on": "已选中", "back": "上一条", "next": "下一条",
    "end_note": "删除的事实以后不再召回，历史留着，能撤回。",
    "standing_note": "常驻记忆在每次对话开头给所有 agent 看，其余的聊到时才召回。",
    "reply": "回一句“存 1 3”或“都存”就行，对哪个接了 Ledger 的 agent 说都可以。不回，什么都不变。",
    "page": "全文在这份文档里，点选后一键复制回复：", "attached": "全文在附件里，打开点选，一键复制回复。",
    "all": "全选", "none": "全不选", "copy": "复制回复", "copied": "已复制，发给任何一个接了 Ledger 的 agent", "nothing": "还没选",
    "store": "存 ", "sep": "、", "of": "（Ledger {day} 的清单）", "open": "：", "quote": "“{}”"}
EN = {
    "lang": "en", "head": "Memory list",
    "add": "New", "standing": "New in the standing memory", "rewrite": "Update", "merge": "Merge",
    "same": "Duplicates", "split": "Split", "end": "Remove", "said": "You said", "text": "Keep", "now": "Before",
    "then": "After", "gone": "Now", "why": "Why", "keywords": "Keywords", "no_keywords": "none", "file": "Document", "plain": "Stored as this one line. Every agent is shown it at the start of a session, not by recall, so it has no title or "
    "keywords.", "edit": "Edit the text", "becomes": " becomes: ", "no_file": "no document", "same_file": "not changed",
    "has_file": "document not changed", "first_file": "document not changed, stays with the first", "since": "stored {}",
    "how": "{} in all. Click to pick, click again to undo; the others stay as they are.", "pick": "Click to pick",
    "on": "Picked", "back": "Previous", "next": "Next",
    "end_note": "A removed fact is not recalled again; its history stays, and it can be undone.",
    "standing_note": "Every agent sees the standing memory at the start of every session; a fact is recalled when it is "
    "about the message.",
    "reply": "Reply “store 1 3” or “store all”, to any agent connected to Ledger. Without a reply nothing changes.",
    "page": "The whole list, to pick from and copy the reply: ",
    "attached": "The whole list is in the attached page; pick there and copy the reply.",
    "all": "All", "none": "None", "copy": "Copy the reply", "copied": "Copied: send it to any agent connected to Ledger",
    "nothing": "Nothing picked yet", "store": "store ", "sep": ", ", "of": " (Ledger list {day})", "open": ": ",
    "quote": "“{}”"}
_KINDS = ("add", "standing", "rewrite", "end", "split", "merge", "same")  # the groups of a list, in this order
_SIGN = {"add": "＋", "standing": "＋", "rewrite": "✎", "end": "－", "split": "⇶", "merge": "⇉", "same": "＝"}  # in the chat
_ICON = {  # on the page, strokes in a square of 24
    "add": "M12 5v14M5 12h14", "end": "M5 12h14", "rewrite": "M5 19l1-4L16 5l3 3L9 18z",
    "split": "M3 12h18M7 12c5 0 4-7 10-7h4M7 12c5 0 4 7 10 7h4",
    "merge": "M3 12h18M17 12c-5 0-4-7-10-7H3M17 12c-5 0-4 7-10 7H3", "same": "M5 9h14M5 15h14"}


def _squash(text: str) -> str:
    return re.sub(r"\W+", "", text).lower()


def _line(text: str) -> str:
    return " ".join(text.split())


# -- the agent's answer -------------------------------------------------------------------------------------------


def parse(answer: str) -> list[dict]:
    """The items of an answer: op, ids, new [{title, text, keywords}], said [who and when, words], why."""
    items: list[dict] = []
    field = None
    for line in answer[answer.find(MARK) + len(MARK):].splitlines() if MARK in answer else []:
        found = _FIELD.match(line)
        if not found:
            if field and line.strip() and items:  # a value that went on over the line
                holder, key = field
                holder[key] = f"{holder[key]} {line.strip()}"
            continue
        key, value = found[1].lower(), found[2].strip()
        if key == "item":
            words = value.lower().split()
            items.append({"op": words[0].strip("*`") if words else "", "ids": [int(n) for n in re.findall(r"\d+", value)],
                          "new": [], "said": "", "why": ""})
            field = None
        elif items:
            item = items[-1]
            if key in ("title", "text", "keywords"):
                if not item["new"] or item["new"][-1].get(key):
                    item["new"].append({"title": "", "text": "", "keywords": ""})
                holder = item["new"][-1]
            else:
                holder = item
            holder[key] = value
            field = (holder, key)
    return items


def _said(value: str, words: str) -> dict | None:
    """Who a quote was said to and when, and the words; None when no message holds them."""
    who, bar, quote = value.partition("|")
    if not bar:
        who, quote = "", value
    quote = quote.strip().strip("“”\"「」")
    pieces = sorted((_squash(piece) for piece in re.split(r"…+|\.{3,}|[“”\"「」]", quote)), key=len)
    longest = pieces[-1] if pieces else ""
    who = who.strip().strip("()（）")
    return {"who": who[:1].upper() + who[1:], "quote": quote} if longest and longest in words else None


def _about(*texts: list[str]) -> set[str]:
    """What *texts* speak of, roughly: their words, and the pairs of characters of a text without spaces."""
    text = " ".join(piece for one in texts for piece in one).lower().replace("用户的", " ").replace("用户", " ")
    pairs = {run[n:n + 2] for run in re.findall(r"[\u3400-\u9fff]+", text) for n in range(len(run) - 1)}
    return pairs | {word for word in re.findall(r"[a-z0-9][a-z0-9.+-]+", text) if word not in ("the", "is", "in", "of", "and", "to", "are")}


def check(item: dict, facts: dict[int, dict], words: str, memory, taken: set) -> str:
    """Why *item* is thrown away, or "" with its quote and its facts as they are now filled in."""
    op, ids, new = item["op"], list(dict.fromkeys(item["ids"])), [part for part in item["new"] if part["text"]]
    if op not in _IDS:
        return "no such kind"
    if op in ("add", "standing"):
        ids = []
    if not _IDS[op][0] <= len(ids) <= _IDS[op][1]:
        return "the wrong number of facts"
    if any(fact not in facts for fact in ids):
        return "a fact that is not there"
    if taken & set(ids):
        return "a fact another item changes"
    # a merge keeps the fact that has a document, where it is; else the one that says it already
    ids.sort(key=lambda fact: (not facts[fact]["document"], not new or _line(facts[fact]["content"]) != _line(new[0]["text"])))
    if len([fact for fact in ids if facts[fact]["document"]]) > 1:
        return "a merge of two documents"
    if (op == "end") != (not new) or op == "split" and len(new) < 2 or op not in ("split", "end") and len(new) != 1:
        return "the wrong number of texts"
    quote = _said(item["said"], words) if item["said"] else None
    if item["said"] and not quote or op in ("add", "standing") and not quote:
        return "a quote that is in no message"
    if not quote and not item["why"]:
        return "no reason"
    for part in new:
        part["text"], part["title"] = _line(part["text"]), _line(part["title"])[:40]
        if len(part["text"]) > (memory.standing_line if op == "standing" else memory.longest):
            return "a text that is too long"
        if op in ("add", "split") and not part["title"]:
            return "a new fact without a title"
        reason = memory.refuses(part["text"])
        if reason:
            return reason
    before = [{key: facts[fact][key] for key in ("fact_id", "title", "content", "keywords", "since", "document", "rev")}
              for fact in ids]
    if op == "rewrite" and _squash(before[0]["content"]) == _squash(new[0]["text"]):
        return "nothing changes"
    about = _about(*([part["title"], part["text"], part["keywords"]] for part in new))
    for fact in before if new else []:
        shared = about & _about([fact["title"], fact["content"], *fact["keywords"]])
        if sum(2 if len(word) > 3 else 1 for word in shared) < 2:  # one word, or two pairs of characters
            return "a text that has nothing to do with the fact it takes the place of"  # a wrong number
    for n, part in enumerate(new if op != "standing" else []):
        part["title"] = part["title"] or before[0]["title"]
        part["keywords"] = _keywords(part, before if op in ("rewrite", "merge") else [], before[0] if before and not n else None)
        if op in ("add", "split") and not part["keywords"]:
            return "a new fact without keywords"
    item |= {"ids": ids, "new": new, "said": quote, "before": before}
    return ""


def _keywords(part: dict, old: list[dict], keeps: dict | None) -> list[str]:
    """The keywords a text is stored with, after its title: those given, else those of the facts it takes the place of
    (a change without any would drop them). *keeps*: the fact whose document stays, whose name goes on finding it."""
    given = [_line(word)[:40] for word in re.split(r"[,，、;；]", part["keywords"]) if word.strip()]
    given = given or [word for fact in old for word in fact["keywords"]]
    name = Path(keeps["document"]).stem[:40] if keeps and keeps["document"] else ""
    if name and name.casefold() in {word.casefold() for word in keeps["keywords"]}:
        given.insert(0, name)
    known = {part["title"].casefold()}
    return [word for word in given if not (word.casefold() in known or known.add(word.casefold()))][:11]


# -- the layout ---------------------------------------------------------------------------------------------------


def _title(item: dict) -> str:
    """What the item is about, as its heading."""
    named = [part["title"] for part in item["new"] if part["title"]] if item["op"] in ("add", "standing", "merge") else []
    named = named or [fact["title"] for fact in item["before"] if fact["title"]]
    if named:
        return named[0]
    text = item["new"][0]["text"] if item["new"] else item["before"][0]["content"]
    return text if len(text) <= 24 else text[:23] + "…"


def _kind(item: dict) -> str:
    """Which of _KINDS it is: a merge whose text one of the facts has already is of duplicates."""
    same = item["op"] == "merge" and _squash(item["new"][0]["text"]) in {_squash(fact["content"]) for fact in item["before"]}
    return "same" if same else item["op"]


def _count(item: dict) -> str:
    """How many facts become how many, where that is what is done."""
    return {"merge": f" {len(item['ids'])}→1", "split": f" 1→{len(item['new'])}"}.get(item["op"], "")


def _groups(items: list[dict]) -> list[tuple[str, list[dict]]]:
    """The items by what is done, each kind together; in a kind, what the user said comes first."""
    ordered = sorted(items, key=lambda item: not item["said"])
    return [(kind, group) for kind in _KINDS if (group := [item for item in ordered if _kind(item) == kind])]


def chat(items: list[dict], words: dict, page: str = "", attached: bool = False) -> str:
    """The list as a message: whole when it is short; with a page, what is merged and split is told there."""
    out = []
    for kind, group in _groups(items):
        out.append(f"{_SIGN[kind]} **{words[kind]}**")
        for item in group:
            op, lines = item["op"], [f"**{item['n']}. {_title(item)}**{_count(item)}"]

            def line(label: str, text: str, lines=lines) -> None:
                lines.append(f"{words[label]}{words['open']}{text}")

            if item["said"]:
                who = f" — {item['said']['who']}" if item["said"]["who"] else ""
                line("said", words["quote"].format(item["said"]["quote"]) + who)
            elif item["why"]:
                line("why", item["why"])
            if op == "end":
                line("now", f"~~{item['before'][0]['content']}~~")
            elif op == "rewrite":
                line("now", item["before"][0]["content"])
                line("then", item["new"][0]["text"])
            elif op in ("add", "standing"):
                line("text", item["new"][0]["text"])
            if op in ("add", "rewrite"):
                line("keywords", words["sep"].join(item["new"][0]["keywords"]) or words["no_keywords"])
            if any(fact["document"] for fact in item["before"]):
                line("file", words["same_file"])
            out.append("  \n".join(lines))  # two spaces: a line break in Markdown, unseen in plain text
    if page:
        out.append(words["attached"] if attached else f"{words['page']}{page}")
    out.append(words["reply"])
    return "\n\n".join(out)


def _marked(texts: list[str], others: list[str], tag: str) -> list[str]:
    """*texts* as HTML, with what none of *others* says in *tag*, wherever in them it stands. Only what a reader would
    miss is marked: a name, a number, a clause; not a changed particle or a word put another way."""
    out = []
    for text in texts:
        pieces = re.findall(r"[A-Za-z0-9_.:/\\+-]+|\s+|.", text)
        held, n = [False] * len(pieces), 0
        while n < len(pieces):
            end = n
            while end < len(pieces) and any("".join(pieces[n:end + 1]) in other for other in others):
                end += 1
            if len(_squash("".join(pieces[n:end]))) >= 3:
                held[n:end] = [True] * (end - n)
            n = max(end, n + 1)
        html_, n = [], 0
        while n < len(pieces):
            end = n
            while end < len(pieces) and held[end] == held[n]:
                end += 1
            front, piece, back = re.fullmatch(r"(\W*)(.*?)(\W*)", "".join(pieces[n:end]), re.S).groups()
            told = not held[n] and (len(_squash(piece)) >= 5 or re.search(r"[A-Za-z0-9]{2}|\d", piece))
            html_ += [html.escape(front), f"<{tag}>{html.escape(piece)}</{tag}>" if told else html.escape(piece),
                      html.escape(back)]
            n = end
        out.append("".join(html_))
    return out


def _panel(item: dict, words: dict) -> str:
    """One item in full, drawn as what happens to the facts: a line runs from what the memory says now to what it
    will say, parts into several for a split, and gathers several into one for a merge."""
    e, op = html.escape, item["op"]
    before, after = [fact["content"] for fact in item["before"]], [part["text"] for part in item["new"]]
    old = _marked(before, after, "del") if after else [e(text) for text in before]
    new = _marked(after, before, "ins") if op == "rewrite" else [e(text) for text in after]
    was = {word.casefold() for fact in item["before"] for word in [fact["title"], *fact["keywords"]]}
    then = {word.casefold() for part in item["new"] for word in [part["title"], *(part["keywords"] or [])]}

    def full(text: str, title: str, keywords: list, others: set, tag: str, foot: str = "") -> str:
        """All of a fact: its title, its text, its keywords, with *tag* on those that are not among *others*."""
        def told(word: str) -> str:
            return f"<{tag}>{e(word)}</{tag}>" if others and word.casefold() not in others else e(word)

        keys = "".join(f"<li>{told(word)}</li>" for word in keywords) or f"<li>{e(words['no_keywords'])}</li>"
        return (f"<strong>{e(title)}</strong>{text}<ul><li>{e(words['keywords'])}</li>{keys}</ul>"
                + (f"<small>{foot}</small>" if foot else ""))

    def foot(fact: dict) -> str:  # a review never changes a document, nor which fact points to it
        file = "no_file" if not fact["document"] else "first_file" if op == "split" else "has_file"
        return e(f"#{fact['fact_id']} · {words['since'].format(fact['since'])} · {words[file]}")

    old = [full(text, fact["title"], fact["keywords"], then, "del", foot(fact)) for text, fact in zip(old, item["before"])]
    new = [f'<span data-part="{n}">{text}</span>' for n, text in enumerate(new, 1)]  # what the user may put right
    new = [full(text, part["title"], part["keywords"], was, "ins", "" if before else e(words["no_file"]))
           if op != "standing" else f"{text}<small>{e(words['plain'])}</small>" for text, part in zip(new, item["new"])]
    rows = []  # the label, where the row's point stands on the line, the sign in it, the text

    def row(label: str, at: str, sign, text: str, kind: str = "") -> None:
        if label and rows:  # a rule between one part and the next, beside the line that joins them and not across it
            rows.append(f'<dt></dt><i class="{"none" if at in ("from", "in first", "alone") else "by"}"></i><dd class="rule"></dd>')
        rows.append(f'<dt class="{kind}">{e(words[label]) if label else ""}</dt><i class="{at}"><b>{sign}</b></i>'
                    f'<dd class="{kind}">{text}</dd>')

    if item["said"]:
        who = f"<small>{e(item['said']['who'])}</small>" if item["said"]["who"] else ""
        row("said", "none", "", e(words["quote"].format(item["said"]["quote"])) + who, "said")
    if op in ("add", "standing"):
        row("text", "alone", "+", new[0], "new")
    elif op == "end":
        row("now", "from", "", old[0], "old")
        row("gone", "to", "−", f"<s>{e(before[0])}</s>", "gone")
    elif op == "rewrite":
        row("now", "from", "", old[0], "old")
        row("then", "to", "", new[0], "new")
    elif op == "split":
        row("now", "from", "", old[0], "old")
        for n, text in enumerate(new, 1):
            row("then" if n == 1 else "", "out last" if n == len(new) else "out", n, text, "new")
    else:
        for n, text in enumerate(old, 1):
            row("now" if n == 1 else "", "in first" if n == 1 else "in", n, text, "old")
        row("then", "to", "", new[0], "new")
    why = f'<p>{e(words["why"])}{words["open"]}{e(item["why"])}</p>' if item["why"] else ""
    return (f'<section class="{op}" hidden><h2>{_icon(_kind(item))}<span>{e(_title(item))}</span><em>{e(words[_kind(item)])}{_count(item)}</em></h2>'
            f"{why}<dl>{''.join(rows)}</dl></section>")


def _icon(kind: str) -> str:
    return f'<svg viewBox="0 0 24 24" aria-hidden="true"><path d="{_ICON.get(kind, _ICON["add"])}"/></svg>'


def _tab(item: dict, words: dict) -> str:
    title = html.escape(_title(item))
    return (f'<button type="button" class="{item["op"]}" data-n="{item["n"]}" aria-pressed="false" '
            f'aria-label="{item["n"]} {title}, {html.escape(words[_kind(item)])}{_count(item)}">{_icon(_kind(item))}'
            f"<span>{item['n']}</span><strong>{title}</strong></button>")


def document(items: list[dict], words: dict, day: str) -> str:
    """The page: one file, nothing loaded from anywhere."""
    tabs = "".join(f"<p>{html.escape(words[kind])}</p>{''.join(_tab(item, words) for item in group)}"
                   for kind, group in _groups(items))
    notes = "".join(f"<p>{html.escape(words[f'{op}_note'])}</p>" for op in ("standing", "end")
                    if any(item["op"] == op for item in items))
    script = json.dumps({key: words[key] for key in ("store", "sep", "nothing", "copied", "all", "none", "pick", "on", "becomes")}
                        | {"of": words["of"].format(day=day)}, ensure_ascii=False).replace("<", "\\u003c")
    text = Path(__file__).with_name("listing.html").read_text(encoding="utf-8")
    for name, value in {"LANG": words["lang"], "HEAD": html.escape(words["head"]), "DAY": html.escape(day),
                        "ALL": words["all"], "COPY": words["copy"], "HOW": html.escape(words["how"].format(len(items))),
                        "BACK": words["back"], "EDIT": words["edit"],
                        "NEXT": words["next"], "WORDS": script, "NOTES": notes, "TABS": tabs,
                        "PANELS": "".join(_panel(item, words) for item in items)}.items():
        text = text.replace(f"@@{name}@@", value)  # the panels last: a fact's text is not looked through for names
    return text


# -- a list, from the answer to the reply -------------------------------------------------------------------------


def _lists(data_dir: Path) -> list[Path]:
    """The lists kept, the latest first; those past their days are removed with their pages."""
    kept = []
    oldest = (datetime.date.today() - datetime.timedelta(days=KEEP_DAYS)).isoformat()
    order = lambda path: (path.name[:10], int(path.stem[11:] or 1))  # noqa: E731 - a day's second list is after its first
    for path in sorted((Path(data_dir) / FOLDER).glob("????-??-??*.json"), key=order, reverse=True):
        if path.name[:10] < oldest:
            path.unlink(missing_ok=True)
            path.with_suffix(".html").unlink(missing_ok=True)
        else:
            kept.append(path)
    return kept


def show(memory, answer: str, words: str) -> dict:
    """Lay out an agent's *answer*. *words*: all the user said in the days it read. {"chat": what to give the user,
    "page": the page's path or "", "items": how many, "thrown": why others are not there}. chat is SILENT when nothing
    is left, and "" when the answer is not a list at all."""
    if MARK not in answer:
        return {"chat": SILENT if SILENT in answer else "", "page": "", "items": 0, "thrown": []}
    facts = {fact["fact_id"]: fact for fact in memory.facts()}
    words = _squash(words)
    items, thrown, taken, count = [], [], set(), {True: 0, False: 0}
    for item in parse(answer):
        reason = check(item, facts, words, memory, taken)
        if not reason and count[bool(item["said"])] >= (FROM_TALKS if item["said"] else FROM_FACTS):
            reason = "more than one review lists"
        if reason:
            thrown.append(f"{item['op']}: {reason}")
            continue
        count[bool(item["said"])] += 1
        taken |= set(item["ids"])
        items.append(item)
    if not items:
        return {"chat": SILENT, "page": "", "items": 0, "thrown": thrown}
    items = [item for _, group in _groups(items) for item in group]
    for n, item in enumerate(items, 1):
        item["n"] = n
    folder = memory.data_dir / FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    _lists(memory.data_dir)
    today, more = datetime.date.today().isoformat(), 1
    while (folder / f"{today}{f'-{more}' if more > 1 else ''}.json").exists():
        more += 1
    name = f"{today}{f'-{more}' if more > 1 else ''}"
    labels = ZH if _CJK.search("".join(part["text"] for item in items for part in item["new"]) or items[0]["why"]) else EN
    page = ""
    if len(items) > IN_CHAT or any(item["before"] for item in items):
        path = folder / f"{name}.html"
        path.write_text(document(items, labels, name[5:]), encoding="utf-8", newline="\n")
        page = str(path)
    (folder / f"{name}.json").write_text(json.dumps({"items": items, "thrown": thrown}, ensure_ascii=False, indent=1),
                                         encoding="utf-8", newline="\n")
    return {"chat": chat(items, labels, page), "attached": chat(items, labels, page, True), "page": page,
            "items": len(items), "thrown": thrown}


_NUMBERS = r"\d{1,2}(?:(?:\s*(?:[,，、和及&+]|and)\s*|\s+)\d{1,2})*"
_BUT = rf"(?:[\s,，]*(?:除了|除|但不要|but|except)\s*第?\s*(?P<but>{_NUMBERS})\s*[条号]?)?"
_PICK = re.compile(
    rf"(?:(?:存|记|保存|记住)(?:下|一下)?\s*第?\s*(?P<some>{_NUMBERS})\s*[条号]?"
    rf"|(?P<all>都存|全存|全部存|全都存|存全部|(?:store|keep|save)\s+all){_BUT}"
    rf"|(?:除了|除)\s*第?\s*(?P<but2>{_NUMBERS})\s*[条号]?[\s,，]*(?:其他|其余|别的)?(?:的)?\s*(?:都|全)存"
    rf"|(?:store|keep|save)\s+(?P<some2>{_NUMBERS})"
    rf"|(?P<none>都不存|都别存|一条都不存|全不存|(?:store|keep|save)\s+none))"
    r"[\s。.!！吧]*(?:[（(]\s*Ledger\s*(?:list\s*)?(?P<day>\d\d-\d\d(?:-\d+)?)[^）)]*[）)])?[\s。.!！]*", re.I)


_EDIT = re.compile(r"\s*(\d{1,2})(?:-(\d))?\s*(?:改成|becomes)\s*[:：]\s*(.+?)\s*", re.I)
REV = "<the rev the merge returned>"  # stands in a call for what only the call before it can tell


class Picked:
    """What a user's reply picks: the list it is from (path, held), its items with the user's own wording put in, and
    what else the reply says (rest)."""

    def __init__(self, path: Path, held: dict, items: list[dict], rest: str):
        self.path, self.held, self.items, self.rest = path, held, items, rest

    def took(self, numbers) -> None:
        """These were stored: a later review does not count them as left."""
        self.held["taken"] = sorted({*self.held.get("taken", []), *numbers})
        self.path.write_text(json.dumps(self.held, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")


def read(data_dir: Path, message) -> Picked | None:
    """The reply *message* as a pick from a list ("存 1 3", "store all but 2", and under it "3 改成：…"), or None."""
    if not isinstance(message, str) or len(message) > 20_000:
        return None
    first, *more = message.strip().split("\n")
    said = _PICK.fullmatch(first.strip()) if len(first) <= 200 else None
    if not said:
        return None
    lists = _lists(data_dir)
    if said["day"]:
        path = next((path for path in lists if path.stem[5:] == said["day"]), None)
    else:
        recent = (datetime.date.today() - datetime.timedelta(days=ANSWER_DAYS)).isoformat()
        path = lists[0] if lists and lists[0].name[:10] >= recent else None
    if path is None:
        return None
    held = json.loads(path.read_text(encoding="utf-8"))
    numbers = {int(n) for n in re.findall(r"\d+", said["some"] or said["some2"] or "")}
    but = {int(n) for n in re.findall(r"\d+", said["but"] or said["but2"] or "")}
    items = [copy.deepcopy(item) for item in held["items"]
             if not said["none"] and (item["n"] in numbers if numbers else item["n"] not in but)]
    rest = []
    for line in more:
        edit = _EDIT.fullmatch(line)
        item = next((item for item in items if edit and item["n"] == int(edit[1])), None)
        part = int(edit[2] or 1) - 1 if edit else 0
        if item and part < len(item["new"]):
            item["new"][part]["text"] = _line(edit[3])
        elif line.strip():
            rest.append(line.strip())
    return Picked(path, held, items, "\n".join(rest))


def calls(item: dict) -> list[dict]:
    """The fact_store calls that do what one item says, in order."""
    ids, expect = item["ids"], {str(fact["fact_id"]): fact["rev"] for fact in item["before"]}
    new = item["new"]
    if item["op"] == "standing":
        return [{"action": "standing", "content": new[0]["text"]}]
    if item["op"] == "end":
        return [{"action": "end", "fact_id": ids[0], "expect": expect}]
    added = [{"action": "add", "title": part["title"], "content": part["text"], "keywords": part["keywords"],
              **({"origin": "said"} if item["said"] else {})} for part in new]
    if item["op"] == "add":
        return added
    first = {"action": "change", "fact_id": ids[0], "title": new[0]["title"], "content": new[0]["text"],
             "keywords": new[0]["keywords"], "expect": expect}
    if item["op"] == "merge":
        if _line(item["before"][0]["content"]) == new[0]["text"]:  # duplicates: no new text, which change would refuse
            first["action"] = "update"
            del first["content"]
        return [{"action": "merge", "fact_id": ids[0], "from": ids[1:], "expect": expect},
                {**first, "expect": {str(ids[0]): REV}}]
    return [first, *added[1:]]


def directive(data_dir: Path, message, who: str, memory) -> dict:
    """What a person approves before fact_store's action ACTION runs: all they picked, in one question."""
    found = read(data_dir, message)
    if not found or not found.items:
        return {"action": "block", "message": "Nothing was done: query is the user's reply to a list of the daily review, "
                                              "word for word, such as 'store 1 3', and this picks nothing from one."}
    zh = host.get_language() == "zh"
    words, revs, lines, moved = ZH if zh else EN, memory.revisions_of, [], []
    for item in found.items:
        for part in item["new"]:
            most = memory.standing_line if item["op"] == "standing" else memory.longest
            wrong = f"{len(part['text'])} characters, at most {most}" if len(part["text"]) > most else memory.refuses(part["text"])
            if wrong:
                return {"action": "block", "message": f"Nothing was done: the text of {item['n']} cannot be stored: {wrong}."}
        now = revs(item["ids"])
        if any(now.get(fact["fact_id"]) != fact["rev"] for fact in item["before"]):
            moved.append(str(item["n"]))
            continue
        texts = " / ".join(part["text"] for part in item["new"]) or item["before"][0]["content"]
        facts = "".join(f" #{fact}" for fact in item["ids"])
        lines.append(f"{item['n']}. {words[_kind(item)]}{_count(item)}{facts}{words['open']}"
                     f"{texts if len(texts) <= _ASKED else texts[:_ASKED - 1] + '…'}")
    day, sep = found.path.stem[5:], words["sep"]
    if not lines:
        return {"action": "block", "message": f"Nothing was done: the facts of {', '.join(moved)} changed since the list was "
                                              "made. The next review looks at them again."}
    head = (f"{who} 要照你在 {day} 清单上选的改记忆，一共 {len(lines)} 条，只问这一次：" if zh else
            f"{who} wants to do what you picked on the list of {day}, {len(lines)} in all. You are asked this once:")
    if moved:
        lines.append(f"（{sep.join(moved)} 不做：列出以后那几条事实又改过）" if zh else
                     f"(Not {sep.join(moved)}: those facts changed after the list was made)")
    return {"action": "approve", "message": head + "\n\n" + "\n".join(lines),
            "seen": json.dumps([calls(item) for item in found.items], ensure_ascii=False)}


def picked(data_dir: Path, message: str) -> str:
    """What an agent is told with a message that picks from a list, else ""."""
    found = read(data_dir, message)
    if not found:
        return ""
    head = (f"[Ledger list of {found.path.stem}] The user's message answers the list the daily review gave them, unless it "
            "plainly answers something else in this conversation. ")
    if not found.items:
        return head + "They picked nothing: store nothing, and say so in a few words."
    call = json.dumps({"action": ACTION, "query": message.strip()}, ensure_ascii=False)
    rest = " They also wrote something the list does not cover: see to that afterwards." if found.rest else ""
    return (f"{head}Make this one fact_store call, exactly as it is; the user is asked once for all of it: {call} Then tell "
            f"them in one line what was stored, and what was not and why.{rest}")


def left(data_dir: Path) -> list[str]:
    """What the lists of the last days held and the user did not take: not to be listed again and again."""
    out = []
    for path in _lists(data_dir):
        held = json.loads(path.read_text(encoding="utf-8"))
        for item in held["items"]:
            if item["n"] not in held.get("taken", []):
                facts = " ".join(f"#{fact}" for fact in item["ids"])
                out.append(_line(f"{path.stem[:10]} {item['op']} {facts} {item['new'][0]['text'] if item['new'] else ''}"))
    return out[:40]
