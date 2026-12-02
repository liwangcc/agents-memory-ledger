"""Classify fact_store writes using the same inputs and store state as the provider."""
from __future__ import annotations

import importlib
import logging
import re
import uuid

from . import approval_text, fact_removal
from .setup_common import message

logger = logging.getLogger(__name__)

# the base's _WRITE_ACTIONS as of 0.30; a later base's own list is read first, so an action it adds asks
_WRITES = frozenset({"add", "update", "remove", "alias", "change", "end", "correct", "revert", "forget", "merge",
                     "rename", "delete_entity", "split", "rebuild_entities"})
_ENTITY = ("alias", "rename", "split", "delete_entity", "rebuild_entities")
_TAGS = re.compile(r"[\s,;]+")


def _flat(text) -> str:
    return " ".join(text.split()) if isinstance(text, str) else ""


def _short(text: str, limit: int = 80) -> str:
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _lost(old, new) -> list[str]:
    kept = {k.casefold() for k in new}
    return [k for k in old if k and k.casefold() not in kept]


def _ask(action: str, said: str, session: str = "", *, once: bool = False) -> dict:
    """*said*: what the person is asked, in approval_text's words (its closing line is the core's)."""
    answer = {"action": "approve", "message": said, "rule_key": f"fact-store:v2:{action}"}
    if once:
        # On older Hermes versions the scope field is ignored. A fresh key still prevents reuse.
        answer.update(approval_scope="once", rule_key=f"{answer['rule_key']}:{uuid.uuid4().hex}")
    elif session:
        answer.update(approval_scope="session", rule_key=f"{answer['rule_key']}:{session}")
    return answer


def _block(en: str, zh: str) -> dict:
    return {"action": "block", "message": message(en, zh)}


def needs_review(orig, args: dict) -> bool:
    action = args.get("action")
    if action == "add":
        return args.get("supersedes") is not None or bool(args.get("entities"))
    return isinstance(action, str) and action != "revert" and (
        action == fact_removal.BATCH_ACTION or action in getattr(orig, "_WRITE_ACTIONS", _WRITES)
    )


def review(orig, read, args: dict, session: str, database: str = "", who: str = "") -> dict | None:
    """Return a Hermes directive, or None for a call that can proceed without asking. *who*: the agent that asks,
    as its approval names it (Codex, Hermes)."""
    action = args.get("action")
    if action == "add" and args.get("supersedes") is not None:  # older prompts: a change of that fact
        action, args = "change", {**args, "fact_id": args["supersedes"]}
    if not needs_review(orig, args):
        return None
    if action in fact_removal.SINGLE_ACTIONS or action == fact_removal.BATCH_ACTION:
        return _remove(orig, read, action, args, database, who)
    declares_names = action in ("add", "update", "change", "correct") and args.get("entities")
    if read is None:
        return _ask(action, approval_text.other(who, action, message("the store cannot be previewed.",
                                                                     "无法预览该事实库。")), session, once=not session)
    split = _declared_split(orig, read, args) if declares_names else ""
    if split:
        write = _fact(orig, read, action, args, session, who) if action != "add" else None
        detail = approval_text.other(who, "split", split)
        return _ask("split", f"{write['message']}\n{detail}" if write else detail, once=True)
    if action == "add":
        return None
    if action in _ENTITY:
        return _entity(orig, read, action, args, session, who)
    return _fact(orig, read, action, args, session, who)


def _remove(orig, read, action: str, args: dict, database: str, who: str) -> dict | None:
    batch = action == fact_removal.BATCH_ACTION
    ids = fact_removal.batch_ids(orig, args.get("fact_ids")) if batch else (
        fact_removal.fact_id(orig, args.get("fact_id")),
    )
    if not ids or ids[0] is None:
        return None  # the handler reports invalid arguments
    if read is None:
        if batch:
            return _block("Cannot preview this store. Batch deletion was blocked.",
                          "无法预览这个事实库，已阻止批量删除。")
        return _ask(action, approval_text.remove(orig, who, [(ids[0], None)], []), once=True)
    plan = fact_removal.preview(read, ids, database)
    if plan.missing:
        if batch:
            missing = fact_removal.id_labels(plan.missing)
            return _block(f"Facts {missing} no longer exist. Nothing was deleted.",
                          f"事实 {missing} 已不存在，本批次未删除任何事实。")
        return None  # the base can reject a missing id or retry scrubbing an existing tombstone
    if batch and len(plan.included) > fact_removal.MAX_BATCH:
        return _block("This batch and its merged history exceed 100 facts. Use a smaller list.",
                      "这批事实及连带历史超过 100 条，请缩小清单。")
    answer = _ask(action, approval_text.remove(orig, who, plan.texts(plan.selected), plan.texts(plan.merged)),
                  once=True)
    answer["approved_args"] = {**args, fact_removal.APPROVED_SNAPSHOT: plan.digest}
    return answer


def _declared_split(orig, read, args: dict) -> str:
    names = importlib.import_module(f"{orig.__name__}.entity_names")
    cleaned = (names._clean_given(name) for name in orig.HolographicMemoryProvider._entities(args))
    declared = tuple(dict.fromkeys(names.entity_key(n) for n in cleaned if names._valid_entity(n, given=True)))
    if not declared or not any(r[1] == "source" for r in read("PRAGMA table_info(entity_aliases)")):
        return ""
    aliases = read(
        f"SELECT ea.alias, e.name, (SELECT COUNT(*) FROM fact_entities fe WHERE fe.entity_id = e.entity_id) "
        f"FROM entity_aliases ea JOIN entities e ON e.entity_id = ea.entity_id "
        f"WHERE ea.source = 'aka' AND ea.alias_key IN ({fact_removal.placeholders(declared)}) "
        "AND NOT EXISTS (SELECT 1 FROM entities other "
        "WHERE other.name_key = ea.alias_key AND other.entity_id != ea.entity_id)",
        declared,
    )
    return ", ".join(message(f'“{_short(a, 40)}” from “{_short(e, 40)}” ({n} linked facts)',
                             f'从“{_short(e, 40)}”拆出“{_short(a, 40)}”（关联 {n} 条事实）')
                     for a, e, n in aliases)


def _duplicate_target(read, fact_id: int, text: str) -> int | None:
    rows = read("SELECT fact_id FROM facts WHERE content = ? AND fact_id != ?", (text, fact_id))
    if rows:
        return rows[0][0]
    if not read("SELECT 1 FROM sqlite_master WHERE name = 'fact_merges'"):
        return None
    rows = read(
        "SELECT m.into_fact_id FROM fact_versions v JOIN fact_merges m ON m.from_fact_id = v.fact_id "
        "JOIN facts f ON f.fact_id = m.into_fact_id "
        "JOIN fact_versions k ON k.version_id = m.into_version_id AND k.status = 'current' "
        "WHERE v.content = ? AND v.status = 'merged' ORDER BY v.version_id DESC LIMIT 1", (text,)
    )
    return rows[0][0] if rows and rows[0][0] != fact_id else None


def _fact(orig, read, action: str, args: dict, session: str, who: str) -> dict | None:
    keywords_of = importlib.import_module(f"{orig.__name__}.text")._keywords
    fact_id = fact_removal.fact_id(orig, args.get("fact_id"))
    rows = read("SELECT content, tags, category FROM facts WHERE fact_id = ?", (fact_id,)) if fact_id is not None else []
    old = rows[0]["content"] if rows else ""
    content = args.get("content")
    new = content.strip() if isinstance(content, str) else ""
    tags, keywords = orig._split_tags(rows[0]["tags"]) if rows else ("", [])
    given = args.get("keywords")
    # change drops the old text's keywords unless they are given again; update, correct and merge replace them
    lost = _lost(keywords, keywords_of(given)) if given is not None or action == "change" else []
    if isinstance(args.get("tags"), str):
        lost += _lost(_TAGS.split(tags), _TAGS.split(orig._split_tags(args["tags"])[0]))
    trust = args.get("trust_delta")
    lower = orig._is_number(trust) and float(trust) < 0
    category = args.get("category")
    if action == "change" and not category:
        category = None
    category_changed = bool(rows) and isinstance(category, str) and category != rows[0]["category"]
    if action == "update" and new and new != old:
        store_module = importlib.import_module(f"{orig.__name__}.store")
        spacing = getattr(store_module, "same_fact_spacing", None)
        if not spacing or not spacing(old, new):
            action = "correct"
    if action == "change" and rows and new and new != old and (duplicate := _duplicate_target(read, fact_id, new)):
        return _ask("end", approval_text.end(orig, who, fact_id, old, held_by=duplicate), session, once=not session)
    if action in ("change", "update"):
        if not rows or (action == "change" and not new):
            return None  # no current fact, or no text: the base refuses it, or an ended fact resumes (nothing is lost)
        named_replacement = action == "change" and args.get("entities") and read(
            "SELECT 1 FROM fact_entities fe JOIN entities e ON e.entity_id = fe.entity_id "
            "WHERE fe.fact_id = ? AND e.entity_type = 'declared' LIMIT 1", (fact_id,)
        )
        if (action == "update" or old in new) and not (lost or lower or category_changed or named_replacement):
            # counts only, as the base logs: a fact's words stay out of the log (its history keeps the text)
            logger.info("holographic-semantic: fact_store %s #%s ran unasked: it only adds (%d new keywords)",
                        action, fact_id, len(_lost(keywords_of(given), keywords)))
            return None
    if action == "end":
        said = approval_text.end(orig, who, fact_id, old, until=args.get("valid_to"))
    elif action == "merge":
        given = args.get("from")
        merged = [i for i in (fact_removal.fact_id(orig, v) for v in (given if isinstance(given, list) else [given]))
                  if i is not None]
        texts = dict(read(f"SELECT fact_id, content FROM facts WHERE fact_id IN ({fact_removal.placeholders(merged)})",
                          merged)) if merged else {}
        said = approval_text.merge(orig, who, fact_id, old, [(i, texts.get(i, "")) for i in merged])
    else:
        said = approval_text.rewrite(
            orig, who, action, fact_id, old, new if action in ("change", "correct") else "", lost=lost,
            trust=float(trust) if lower else None,
            category=(_short(_flat(rows[0]["category"])), _short(_flat(category))) if category_changed else None,
            entities=bool(action == "change" and args.get("entities")))
    if action in ("change", "update"):
        return _ask(action, said)
    return _ask(action, said, session, once=not session)


def _entity(orig, read, action: str, args: dict, session: str, who: str) -> dict | None:
    entity_names = importlib.import_module(f"{orig.__name__}.entity_names")

    def key_of(name):
        return entity_names.entity_key(entity_names._clean_given(name))

    def ids(name) -> set:  # as the base's entity_ids: the entities a name or an alias belongs to
        key = key_of(name)
        return {r[0] for r in read("SELECT entity_id FROM entities WHERE name_key = ? UNION "
                                   "SELECT entity_id FROM entity_aliases WHERE alias_key = ?", (key, key))}

    more = orig.HolographicMemoryProvider._entities(args) if action == "delete_entity" else []
    names = [n for n in (args.get("entity"), *more) if isinstance(n, str)]
    other = args.get("content") if isinstance(args.get("content"), str) else ""
    found = set().union(*map(ids, names))
    if action == "alias":  # one more name adds; a name that is an entity of its own is merged into this one
        found = {r[0] for r in read("SELECT entity_id FROM entities WHERE name_key = ?", (key_of(other),))} - found
    if action == "rebuild_entities":
        count = read("SELECT COUNT(*) FROM facts")[0][0]
    elif not found:
        return None  # alias: nobody has that name yet; otherwise no entity has the name, and the base says so
    else:
        count = read("SELECT COUNT(DISTINCT fact_id) FROM fact_entities WHERE entity_id IN "
                     f"({','.join('?' * len(found))})", sorted(found))[0][0]
    said = ", ".join(f"“{_short(n, 40)}”" for n in names) or message("every fact's names", "全部事实的名称")
    if action in ("alias", "rename"):
        said += (" ← " if action == "alias" else " → ") + f"“{_short(other, 40)}”"
    return _ask(action, approval_text.other(who, action, said + message(f" ({count} memories mention it)",
                                                                       f"（{count} 条记忆提到它）")),
                session, once=not session)
