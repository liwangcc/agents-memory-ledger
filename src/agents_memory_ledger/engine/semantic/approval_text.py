"""What a person is asked before a write, in English or Chinese (memory.toml approvals.language, via
host.get_language). Who asks comes first, then the facts in their own words: a rewrite shows what the fact says now
and what it would say (whole, or around the part that differs when only that changed); a deletion lists every fact
it erases, the facts merged into them included. The host draws the buttons around it. A text the engine takes for a
credential is not shown."""
from __future__ import annotations

from .setup_common import message

WHOLE = 200  # a rewrite shows texts up to this long whole, a longer one around the part that differs
CONTEXT = 20  # characters kept on each side of that part
LIST_CHARS, LIST_MAX = 80, 20  # a list of facts: each cut at LIST_CHARS characters, the first LIST_MAX of them
_CLOSE = ("Approving allows this one action only.", "同意只对这一次有效。")
_HIDDEN = ("[not shown: looks like a credential]", "[不显示：疑似凭据]")
_VERBS = {"change": ("change a memory", "修改一条记忆"), "correct": ("correct a memory", "更正一条记忆"),
          "update": ("update a memory", "更新一条记忆"), "end": ("mark a memory as no longer true", "把一条记忆标为已不再成立"),
          "merge": ("merge memories", "合并记忆"), "alias": ("add another name to a name", "给一个名称加别名"),
          "rename": ("rename a name", "给一个名称改名"),
          "split": ("split a name in two", "把一个名称拆成两个"), "delete_entity": ("delete a name", "删除一个名称"),
          "rebuild_entities": ("rebuild the index of names", "重建名称索引"), "remove": ("remove a memory", "移除一条记忆")}


def flat(text) -> str:
    return " ".join(text.split()) if isinstance(text, str) else ""


def close(body: str) -> str:
    return f"{body}\n\n{message(*_CLOSE)}"


def _who(who: str) -> str:
    return who or message("An agent", "某个 Agent")


def _head(en: str, zh: str, who: str, **values) -> str:
    return message(en, zh).format(who=_who(who), **values)


def _shown(orig, full: str, part: str | None = None) -> str:
    """*part* of *full* (all of it by default), or the notice that it is not shown."""
    return message(*_HIDDEN) if full and orig._secret_in(full) else (full if part is None else part)


def _cut(text: str, limit: int = LIST_CHARS) -> str:
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _around(old: str, new: str) -> tuple[str, str, str]:
    """(old, new, how the fact starts): both whole when short; else each from CONTEXT characters before the first
    difference to CONTEXT after the last, so every change is in it, and the start to tell the fact by ("" when the
    part shown starts there)."""
    if max(len(old), len(new)) <= WHOLE:
        return old, new, ""
    at = next((i for i, (a, b) in enumerate(zip(old, new)) if a != b), min(len(old), len(new)))
    same = next((i for i, (a, b) in enumerate(zip(reversed(old[at:]), reversed(new[at:]))) if a != b),
                min(len(old), len(new)) - at)
    start = max(0, at - CONTEXT)

    def part(text: str) -> str:
        end = min(len(text), len(text) - same + CONTEXT)
        return ("…" if start else "") + text[start:end] + ("…" if end < len(text) else "")

    return part(old), part(new), (_cut(old, 40) if start else "")


def rewrite(orig, who: str, action: str, fact_id, old: str, new: str, *, lost=(), trust=None, category=None,
            entities: bool = False) -> str:
    heads = {"change": ("{who} wants to change a memory (#{id}).", "{who} 想修改一条记忆（#{id}）。"),
             "correct": ("{who} wants to correct a memory (#{id}): it was recorded wrong.",
                         "{who} 想更正一条记忆（#{id}），原来记错了。"),
             "update": ("{who} wants to update a memory (#{id}).", "{who} 想更新一条记忆（#{id}）。")}
    lines = [_head(*heads.get(action, heads["change"]), who, id=fact_id), ""]
    old, new = flat(old), flat(new)
    if new and new != old:
        was, will, starts = _around(old, new)
        if starts:
            lines.append(message("Only the part that differs is shown. The memory starts: ",
                                 "只显示改动的部分。这条记忆开头是：") + _shown(orig, old, starts))
        lines += [message("Now: ", "原来：") + _shown(orig, old, was), message("New: ", "改成：") + _shown(orig, new, will)]
    elif old:
        lines.append(_shown(orig, old))
    if lost:
        lines.append(message("Keywords or tags it loses: ", "同时去掉关键词或标签：") + message(", ", "、").join(lost))
    if trust is not None:
        lines.append(message(f"Trust lowered by {abs(trust):g}.", f"可信度降低 {abs(trust):g}。"))
    if category:
        lines.append(message("Category: ", "类别：") + f"{category[0]} → {category[1]}")
    if entities:
        lines.append(message("The names it is linked to may be replaced.", "它原来关联的名称可能被替换。"))
    return "\n".join(lines)


def end(orig, who: str, fact_id, old: str, *, until=None, held_by=None) -> str:
    if held_by is not None:
        head = _head("{who} wants to mark a memory as no longer true (#{id}): its new text is already memory #{dup}.",
                     "{who} 想把一条记忆标为「已不再成立」（#{id}）：新内容已经是记忆 #{dup}。", who, id=fact_id, dup=held_by)
    else:
        head = _head("{who} wants to mark a memory as no longer true (#{id}). It will not be recalled any more; its "
                     "history is kept.", "{who} 想把一条记忆标为「已不再成立」（#{id}），以后不再召回，历史里还留着。",
                     who, id=fact_id)
        if until:
            head += message(f" No longer true from {until}.", f"从 {until} 起不再成立。")
    return f"{head}\n\n{_shown(orig, flat(old))}"


def merge(orig, who: str, fact_id, kept: str, merged: list) -> str:
    """*merged*: (fact id, text) of each fact that becomes part of *fact_id*."""
    head = _head("{who} wants to merge {n} into memory #{id}.", "{who} 想把 {n} 条记忆并入 #{id}。", who,
                 n=message(f"{len(merged)} memor{'y' if len(merged) == 1 else 'ies'}", str(len(merged))), id=fact_id)
    lines = [head, "", message("Kept: ", "保留：") + f"#{fact_id} {_shown(orig, flat(kept))}"]
    lines += [message("Merged in: ", "并入：") + f"#{i} {_shown(orig, flat(text))}" for i, text in merged]
    return "\n".join(lines)


def _listed(orig, facts: list) -> list[str]:
    lines = [f"#{i} {_shown(orig, flat(text), _cut(flat(text)))}" for i, text in facts[:LIST_MAX]]
    if len(facts) > LIST_MAX:
        rest = message(", ", "、").join(f"#{i}" for i, _ in facts[LIST_MAX:])
        lines.append(message(f"And {len(facts) - LIST_MAX} more, by number: ", f"另外 {len(facts) - LIST_MAX} 条只列编号：")
                     + rest)
    return lines


def remove(orig, who: str, selected: list, merged: list) -> str:
    """A permanent deletion. *selected*: (fact id, text or None) of each fact the call names; *merged*: of each fact
    merged into them earlier, which goes with them."""
    one = len(selected) == 1
    if one:
        head = _head("{who} wants to permanently delete a memory (#{id}) and its whole history.",
                     "{who} 想永久删除一条记忆（#{id}），连同它的全部历史版本。", who, id=selected[0][0])
    else:
        head = _head("{who} wants to permanently delete {n} memories and their whole history.",
                     "{who} 想永久删除 {n} 条记忆，连同它们的全部历史版本。", who, n=len(selected))
    lines = [head, message(f"{'It' if one else 'They'} cannot be recovered from the store (earlier backups are not "
                           "affected).", "删除后在库里找不回（之前做过的备份不受影响）。"), ""]
    if one and selected[0][1] is not None:
        lines.append(_shown(orig, flat(selected[0][1])))
    elif not one:
        lines += _listed(orig, [(i, text or "") for i, text in selected])
    if merged:
        lines += ["", message(f"Merged into {'it' if one else 'them'} earlier, and deleted with "
                              f"{'it' if one else 'them'} ({len(merged)}):",
                              f"以前并入{'它' if one else '它们'}的 {len(merged)} 条也会一起删除：")]
        lines += _listed(orig, merged)
    return "\n".join(lines).rstrip()


def other(who: str, action: str, detail: str) -> str:
    """An action this module has no words of its own for, with the gate's own detail (names, counts)."""
    verb = _VERBS.get(action, (action, action))
    return _head("{who} wants to " + verb[0] + ": ", "{who} 想" + verb[1] + "：", who) + detail


def lower_trust(orig, who: str, fact_id, text: str) -> str:
    head = _head("{who} wants to lower the trust of a memory (#{id}): it did not help.",
                 "{who} 想降低一条记忆的可信度（#{id}），因为它没帮上忙。", who, id=fact_id)
    return f"{head}\n\n{_shown(orig, flat(text))}" if text else head


def document(orig, who: str, fact_id, text: str, old: int, new: int) -> str:
    """Replacing the document kept with a fact (*old* characters now, *new* after), or deleting it (*new* 0). The
    fact's own text says which document it is."""
    head = _head("{who} wants to replace the document kept with a memory (#{id}): {old} characters now, {new} after.",
                 "{who} 想替换一条记忆（#{id}）附带的文档：现在 {old} 字，替换后 {new} 字。",
                 who, id=fact_id, old=old, new=new) if new else _head(
        "{who} wants to delete the document kept with a memory (#{id}, {old} characters). The memory itself stays.",
        "{who} 想删除一条记忆（#{id}）附带的文档（{old} 字）。记忆本身保留。", who, id=fact_id, old=old)
    return f"{head}\n\n{_shown(orig, flat(text))}" if text else head


def revise_experience(who: str, record: str) -> str:
    return _head("{who} wants to revise an experience record ({record}).", "{who} 想修订一条经验记录（{record}）。",
                 who, record=_cut(record, 120))
