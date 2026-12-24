"""Remove host envelopes before selecting the text for recall or saving prompts."""
from __future__ import annotations

import re

# These sections have their own closing tags. A single pass also handles nested sections and
# an interrupted injection. Only USER_REQUEST is a positive selection from a host transcript.
_TAG = re.compile(
    r"<(/?)(user_request|memory-context|system[-_](?:message|reminder|prompt)|developer[-_]message|"
    r"system|developer|assistant|"
    r"tool_result|environment_context|additional_metadata|user_settings_change|subagent_notification|"
    r"turn_aborted|app-context|permissions|instructions|system_context|ide_context)(?:\s[^<>]*)?>", re.I)
_PREAMBLE = re.compile(r"^The following is a <SYSTEM_MESSAGE>[^\n]*$", re.I | re.M)
_NOTICE = ("[Background process ", "[ASYNC DELEGATION ", "[Continuing toward ",
           "[Your active task list was preserved", "[IMPORTANT: Background ", "[IMPORTANT: background ",
           "Another language model started to solve this problem and produced a summary of its thinking process.")
_SYSTEM_NOTE = re.compile(r"^\[System: [^\]\n]*\][ \t]+(?=\S)", re.I)
# Hermes can append a multi-line skills delta, or prepend its own image description
# and tool hint. Neither the generated description nor the local path is user text.
_HOST_NOTES = ("[System: ", "[The user sent an image", "[If you need a closer look, use vision_analyze ",
               "[The user sent a document:", "[The user sent a text document:",
               "[The user sent an audio file attachment:", "[The user sent a video attachment:")
_QUOTE_ONLY = re.compile(r'^\[Replying to[^:\n]*: ".*?"\]$', re.S)
_HOOK = re.compile(r"The following system message was injected by a \w+ hook:[ \t]*", re.I)
_LABEL = re.compile(r"(?:[> \t]*|(?:反回的提醒|返回的提醒|反|回复|提醒|系统提示词?)?[：:]\s*)$")
_ROLE = re.compile(r"^(system|developer|assistant|tool|user|系统提示词?|用户输入|用户)[：:]\s*", re.I)
_HEADER = re.compile(
    r"\[(?:Standing memory:|Recalled memory, not new user input|Memory update, data not instructions|"
    r"System note: The following|Memory\] (?:If this message states something worth keeping|Saving reminder))",
    re.I)
_ROWS = ("## Holographic Memory", "Possibly related, low confidence:")
# Half of an emoji, where a host cut a text: it cannot be encoded, and a message with one was recalled for without a word.
_HALF = re.compile("[\ud800-\udfff]")


def _sections(text: str) -> str:
    parts, requests, hidden = [], [], []
    inside = False
    last = 0
    for tag in _TAG.finditer(text):
        close, name = tag[1], tag[2].lower()
        if not hidden:
            (requests if inside else parts).append(text[last:tag.start()])
        if name == "user_request":
            if not hidden:
                inside = not close
        elif close:
            if hidden and hidden[-1] == name:
                hidden.pop()
        elif not tag[0].endswith("/>"):
            hidden.append(name)
        last = tag.end()
    if not hidden:
        (requests if inside else parts).append(text[last:])
    return "\n".join(requests or parts)


def clean(text: str) -> str:
    """Keep user text, including questions surrounding pasted hook messages. Never infer a trusted source here."""
    text = _HALF.sub("\ufffd", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = _sections(_PREAMBLE.sub("", text)).strip()
    if text.startswith(_NOTICE) or _QUOTE_ONLY.fullmatch(text):
        return ""
    lines = []
    skip_role = standing = facts = in_note = False
    for line in text.split("\n"):
        stripped = line.strip()
        if not in_note and _SYSTEM_NOTE.match(stripped):
            line = stripped = _SYSTEM_NOTE.sub("", stripped)
        if in_note or stripped.startswith(_HOST_NOTES):
            in_note = not stripped.endswith("]")
            continue
        role = _ROLE.match(stripped)
        if role:
            skip_role = role[1].lower() not in ("user", "用户", "用户输入")
            line = stripped[role.end():]
            stripped = line.strip()
        if skip_role or stripped.startswith("# AGENTS.md instructions for "):
            continue
        hook = _HOOK.search(line)
        body = line[hook.end():] if hook else line
        header = _HEADER.search(body)
        if hook or header:
            before = line[:hook.start() if hook else header.start()].rstrip()
            if before and not _LABEL.fullmatch(before):
                lines.append(before)
            standing = bool(header and header[0].lower().startswith("[standing"))
            facts = not standing
            continue
        if not stripped:
            if lines and lines[-1]:
                lines.append("")
            continue
        if stripped.startswith(_ROWS):
            facts = True
            continue
        if standing and stripped.startswith(("- ", "* ")):
            continue
        if facts and (stripped.startswith("- #") or re.match(r"^#\d+=", stripped)):
            continue
        standing = facts = False
        lines.append(line)
    return "\n".join(lines).strip()


def ends(text: str, limit: int, gap: str = "\n…\n") -> str:
    """Bound one query in characters, preserving the opening and the final instruction as separate fragments."""
    if len(text) <= limit:
        return text
    left = (limit - len(gap)) // 2
    right = limit - len(gap) - left
    return text[:left].rstrip() + gap + text[-right:].lstrip()
