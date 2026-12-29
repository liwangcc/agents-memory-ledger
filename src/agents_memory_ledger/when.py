"""The days a message names by their distance from today, worked out beside the words: 明天 -> 明天（12月23日周三）.

A stored fact names its day by the date or the weekday, and neither the search nor the judge knows what day it is: of 24
made-up questions the fact of the right day passed the judge for 10 as typed, for 23 worked out (training/runs/dates-20261222).
Fixed phrases only, by this machine's date. What repeats (每周三, Mondays) and spans (周一到周五) name no one day and stay.
shortcut: a weekday alone is the next one to come, also in "how did Wednesday go"; read the tense if that costs recalls."""
from __future__ import annotations

import re
from calendar import monthrange
from datetime import date, timedelta

_DAYS = {"大前天": -3, "前天": -2, "昨": -1, "今": 0, "明": 1, "后天": 2, "大后天": 3}
_AWAY = {"上上": -2, "上": -1, "last": -1, "这": 0, "本": 0, "this": 0, "下": 1, "next": 1, "下下": 2}
_ENGLISH = {"day before yesterday": -2, "yesterday": -1, "last night": -1, "today": 0, "tonight": 0, "this morning": 0,
            "this afternoon": 0, "this evening": 0, "tomorrow": 1, "day after tomorrow": 2}
_WEEK = "monday tuesday wednesday thursday friday saturday sunday".split()
_COUNTED = "(?![个次项件场条节名位份种台]|天(?!气))"  # 这周三个会: three meetings this week, not Wednesday
_ZH = re.compile(
    r"(?P<day>大前天|(?<![以之从目提])前天(?!数)|[昨今明](?=[天日晚夜早晨])|大后天|(?<![今以之最然先])后天(?![气性数]))(?:(?<=[昨今明])[天日晚夜早晨])?"
    r"|(?<![一二两三四五六七八九十几\d每逢隔到至~—-])(?<!每个)(?P<of>上上|下下|[上下这本])?个?(?:周|星期|礼拜)"
    rf"(?P<weekday>一(?![直次共起样般定些旦边个])|[二三四五六]{_COUNTED}|日(?![程志报常均期历])|天(?!气)|末)"
    r"(?!\s*[到至~—-]\s*(?:周|星期|礼拜)?[一二三四五六日天])"
    r"|(?P<week>上上|下下|[上下这本])个?(?:周|星期|礼拜)(?![期年岁报末]|[一二三四五六日天]\s*[到至~—-])"
    r"|(?P<month>[上下这本])个?月(?P<edge>[底末初])?|(?<![\d一二三四五六七八九十个每])(?P<end>月[底末])"
    r"|(?P<year>[今明去](?=年)|(?<![以之])[前后](?=年))年")
_EN = re.compile(
    r"\b(?P<day>(?:the )?day (?:after tomorrow|before yesterday)|today|tonight|tomorrow|yesterday|last night|this (?:morning|afternoon|evening))\b"
    rf"|(?<!every )(?<!each )(?<!to )(?<!through )\b(?:(?P<of>this|next|last) )?(?P<weekday>{'|'.join(_WEEK)}|weekend)\b"
    rf"(?!\s*(?:to|through|-|–)\s*(?:{'|'.join(_WEEK)}))"
    r"|\b(?P<end>end of (?:the|this|next) month)\b|\b(?P<span_of>this|next|last) (?P<span>week|month|year)\b", re.I)
_GIVEN = re.compile(r"\s*[（(,]?\s*(?:\d{1,4}\s*[年月号/]|(?:the )?(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]* \d)", re.I)
_DAY_ZH = r"(?:\d{4}年)?(?:\d{1,2}月[底末初]?)?(?:\d{1,2}日)?(?:周[一二三四五六日])?"
_DAY_EN = (r"(?:[A-Z][a-z]+day )?(?:January|February|March|April|May|June|July|August|September|October|November|December)"
           r"(?: \d{1,2})?(?: \d{4})?")
_ADDED = re.compile(rf"（(?=\d){_DAY_ZH}(?:到{_DAY_ZH})?）| \((?:{_DAY_EN}(?: to {_DAY_EN})?|(?:19|20)\d\d)\)")


def dated(text: str, today: date | None = None) -> str:
    """*text* with each such phrase followed by its date in brackets; one that already says its date stays."""
    today = today or date.today()
    monday = today - timedelta(today.weekday())

    def month(away: int) -> date:
        at = today.year * 12 + today.month - 1 + away
        return date(at // 12, at % 12 + 1, 1)

    def last(first: date) -> date:
        return first.replace(day=monthrange(first.year, first.month)[1])

    def weekday(n: int, of: str | None) -> date:
        return today + timedelta((n - today.weekday()) % 7) if of is None else monday + timedelta(7 * _AWAY[of.lower()] + n)

    def zh(d: date, named: bool = True) -> str:
        return (f"{d.year}年" if d.year != today.year else "") + f"{d.month}月{d.day}日" + (f"周{'一二三四五六日'[d.weekday()]}" if named else "")

    def en(d: date, named: bool = True) -> str:
        return (f"{d:%A} " if named else "") + f"{d:%B} {d.day}" + (f" {d.year}" if d.year != today.year else "")

    def chinese(m: re.Match) -> str:
        if m["day"]:
            return zh(today + timedelta(_DAYS[m["day"]]))
        if m["weekday"] == "末":
            first = weekday(5, m["of"] or "这")
            return f"{zh(first, False)}到{zh(first + timedelta(1), False)}"
        if m["weekday"]:
            return zh(weekday("一二三四五六日".find(m["weekday"].replace("天", "日")), m["of"]))
        if m["week"]:
            first = weekday(0, m["week"])
            return f"{zh(first, False)}到{zh(first + timedelta(6), False)}"
        if m["month"] or m["end"]:
            first = month(_AWAY[m["month"] or "本"])
            if m["end"] or m["edge"] in ("底", "末"):
                return zh(last(first))
            return (f"{first.year}年" if first.year != today.year else "") + f"{first.month}月" + (m["edge"] or "")
        return f"{today.year + {'前': -2, '去': -1, '今': 0, '明': 1, '后': 2}[m['year']]}年"

    def english(m: re.Match) -> str:
        if m["day"]:
            return en(today + timedelta(_ENGLISH[m["day"].lower().removeprefix("the ")]))
        if m["weekday"]:
            if m["weekday"].lower() == "weekend":
                first = weekday(5, m["of"] or "this")
                return f"{en(first, False)} to {en(first + timedelta(1), False)}"
            return en(weekday(_WEEK.index(m["weekday"].lower()), m["of"]))
        if m["end"]:
            return en(last(month("next" in m["end"].lower())))
        away = _AWAY[m["span_of"].lower()]
        if m["span"].lower() == "week":
            return f"{en(monday + timedelta(7 * away), False)} to {en(monday + timedelta(7 * away + 6), False)}"
        return f"{month(away):%B %Y}" if m["span"].lower() == "month" else str(today.year + away)

    def beside(m: re.Match, worked_out, form: str) -> str:
        return m[0] if _GIVEN.match(m.string, m.end()) else m[0] + form.format(worked_out(m))

    return _EN.sub(lambda m: beside(m, english, " ({})"), _ZH.sub(lambda m: beside(m, chinese, "（{}）"), text))


def typed(text: str) -> str:
    """*text* without the dates that dated() put beside its phrases: how long a message is goes by what somebody wrote."""
    return _ADDED.sub("", text)
