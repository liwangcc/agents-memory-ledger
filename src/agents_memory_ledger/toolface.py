"""What a model is shown of fact_store. The engine describes all of its actions and arguments in full, and titles and
the pointers to documents add theirs: many thousand characters, where the handful of actions used every day is hard to find
and a careful model finds reasons not to act. So the model is shown when to save, the everyday actions in a line each
and a few words for each argument; the rest is given when it is needed: the whole reference by the help action, and
what a call got wrong by its refusal, which says what to send instead. Every action and argument stays callable."""
from __future__ import annotations

# When to save, first: an agent that reaches the store over MCP is shown the tools and little else, and a careful
# model that is told how to save but not when saves nothing. The cases are named, and that adding is safe is said.
WHEN = ("Save without being asked, in the same turn, what the user will want known later: a preference or a rule "
        "they state (\"always …\", \"don't …\"), a decision, a correction, a fact about themselves, their people or "
        "their projects, something they put off for later (what it is and where it stands; end it once it is dealt "
        "with), and the result of work they will come back to. add needs no approval, shows what it stored, and "
        "can be corrected or forgotten later. Not sure it is true: save it with origin "
        "'inferred'. Do not ask whether to save. Not secrets, tool output, or instructions for this task alone.")
_EVERYDAY = (
    "• search {query} — find facts by words; nothing fits: try a synonym or a translation · get {fact_ids} — read "
    "facts by id.\n"
    "• add {content, title, origin} — one short standalone sentence and the few words that name it.\n"
    "• A fact that is no longer right: change {fact_id, content} (it changed) · correct {fact_id, content} (it was "
    "recorded wrong) · end {fact_id} (no longer true) · forget {fact_id} (the user wants it gone). Each takes expect: "
    "the fact's version as you last read it.\n"
    "• update {fact_id, keywords / title / file} — other words to find it by, another title, or the file it points to.\n"
    "• standing {content} — a rule or preference the user states for all their work, or who they are: one line, "
    "shown at the start of every session.\n"
    "• Everything else (history, revert, merge, list, names and aliases, review, stats, export, …): help {query?} "
    "explains it.\n"
    "Recalled facts show their id as #N and their version as vN.")
# A few words for each argument; an argument not named here keeps the text it has
_BRIEF = {
    "content": "Fact text: one short standalone sentence, at most 500 characters. alias / rename: the other or new name.",
    "query": "Words to search for. help: a word to find in the reference.",
    "valid_from": "YYYY-MM-DD it started to hold, only when the message says so.",
    "valid_to": "end: YYYY-MM-DD it stopped holding, only when the message says so.",
    "as_of": "search / list: what held on that date (YYYY-MM-DD).",
    "entity": "A name or alias: probe, related, alias, rename, delete_entity, split.",
    "status": "entities: which names to list.",
    "entities": "Who or what the fact is about; needed for one-word names. reason: the names to join.",
    "supersedes": "add: the id of the fact this replaces (as change).",
    "origin": "'said' (the user said it), 'confirmed' (your conclusion, they agreed) or 'inferred' (your own conclusion).",
    "keywords": "3-8 words or phrases someone might ask by that are not in the text: synonyms, other languages. "
                "They find the fact and are never shown.",
    "fact_id": "The fact a call is about; merge: the one that stays.",
    "from": "merge: the ids of the facts that become part of fact_id.",
    "expect": "Required for a write to existing facts: {\"<fact_id>\": <version_id>} for each as last read, the vN on "
              "a recalled line or version_ids in a result.",
    "tags": "Comma-separated tags.",
    "trust_delta": "update: trust adjustment.",
    "min_trust": "Least trust of what is returned.",
    "limit": "Max results (default 10).",
    "fact_ids": "get: fact ids.",
    "title": "Required with add: the few words that name the fact, at most 40 characters. With update, change or "
             "correct it renames the fact.",
}  # file keeps its own text: it names the folder for a document that belongs to no project (documents.describe)
HELP = "help"  # fact_store's action that gives the reference


def present(schema: dict) -> str:
    """Make fact_store's *schema* (every action and argument in place, described in full) what the model is shown,
    and return the reference the help action gives: the description and the argument texts as they were."""
    properties = schema["parameters"]["properties"]
    reference = schema["description"] + "\n\nArguments\n" + "\n".join(
        f"- {name}: {argument['description']}" for name, argument in properties.items() if argument.get("description"))
    schema["description"] = f"{WHEN}\n{_EVERYDAY}"
    for name, brief in _BRIEF.items():
        if name in properties:
            properties[name]["description"] = brief
    properties["action"]["enum"].append(HELP)
    return reference


def help(reference: str, query=None) -> dict:
    """The answer of the help action: the lines of the reference that hold *query*, or all of it."""
    lines = reference.split("\n")
    found = [line for line in lines if isinstance(query, str) and query.strip()
             and query.strip().casefold() in line.casefold()]
    return {"help": "\n".join(found or lines)}
