"""What a model is shown of fact_store. Each fact is also a file (mapped.py), and an agent reads, searches, changes
and ends facts with its own file tools; the tool keeps what files do not stand in for: search, a new fact, a
deletion for good, the standing memory, and a few actions used seldom. So the model is shown when to save, those
actions in a line each and a few words for each argument. The rest is given when it is needed: the reference by the
help action, and what a call got wrong by its refusal, which says what to send instead.

The engine's arguments that only its other actions took are not shown and not taken (_GONE): a fact's category, tags
and start date are lines of its file. The actions for changing a fact by id stay callable for an agent that has no
file tools; the reference names them, the description does not."""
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
    "• search {{query}} — find facts by words; nothing fits: try a synonym or a translation.\n"
    "• add {{content, title, origin}} — one short standalone sentence and the few words that name it.\n"
    "• Each fact #N is also a file, {folder}/N.md: read, search and change facts there with your own file tools. "
    "Change its text or its header lines to change the fact; delete the file when the fact is no longer true. Leave "
    "its fact and rev lines as they are.\n"
    "• forget {{fact_id, expect}} — the user wants it gone for good.\n"
    "• standing {{content}} — a rule or preference the user states for all their work, or who they are: one line, "
    "shown at the start of every session.\n"
    "• Everything else (history, revert, merge, names and aliases, review, working without file tools): help "
    "{{query?}} explains it.\n"
    "Recalled facts show their id as #N.")
# What the help action answers with: the files in full, the actions used seldom, and those for an agent without
# file tools
_REFERENCE = (
    "Fact files\n"
    "Each current fact #N is the file {folder}/N.md: a header between two --- lines, then the fact's text (one "
    "short standalone sentence, at most 500 characters).\n"
    "Header lines you may change: title (the few words that name the fact, required, at most 40 characters) · "
    "keywords (comma-separated words to find it by that are not in its text) · origin (said, confirmed or inferred: "
    "who stands behind the text; set it when you change the text) · about (the people or things the fact is about) · "
    "category (user_pref, project or tool) · tags · since (YYYY-MM-DD it started to hold) · file (the absolute path "
    "of a document with longer material: a file in the project it belongs to, or in {documents} when it belongs to "
    "none).\n"
    "The fact and rev lines are the memory service's. A change is taken only while rev is the fact's revision: read "
    "the file, then change it. A change that is not taken is kept in {folder}/rejected, the file says again what "
    "memory holds, and you are told why.\n"
    "Deleting the file ends the fact (no longer true); revert brings it back. A new file without fact and rev lines "
    "becomes a new fact, named by its title line or else by its file name.\n"
    "\n"
    "Actions\n"
    "• search {{query, limit?}} · add {{content, title, origin, keywords?, entities?, file?}} — file: the absolute "
    "path of a document with longer material, written first with your own file tools.\n"
    "• forget {{fact_id, expect}} — deleted for good, history included · forget_many {{fact_ids, expect}}.\n"
    "• history {{fact_id}} — the fact's past versions · revert {{fact_id, expect}} — undo its last change, correction "
    "or end.\n"
    "• merge {{fact_id: <keep>, from: [<id>, …], expect}} — two facts say the same thing: the others become part of "
    "fact_id, their history kept under it.\n"
    "• probe {{entity}} — every fact about a person or thing · entities — the known names with their aliases · alias "
    "{{entity, content: <other name>}} — one entity, two names · rename {{entity, content: <new name>}} · split "
    "{{entity: <an alias>}} — two people under one name · delete_entity {{entity}} or {{entities: [...]}} — a name "
    "that is not a name.\n"
    "• review — clean-up candidates · stats · standing {{content}}.\n"
    "expect: {{\"<fact_id>\": <rev>}} for each fact a call names, as last read: the rev line of its file, or rev in "
    "a result. Nothing is written unless each fact is still at that revision; if one is not, you are told what it "
    "says now.\n"
    "Without file tools: get {{fact_ids}} and list read facts · change {{fact_id, content, expect}} (it changed) · "
    "correct {{fact_id, content, expect}} (it was recorded wrong) · end {{fact_id, expect}} (no longer true) · update "
    "{{fact_id, keywords / title / file, expect}}.")
# A few words for each argument the tool takes
_BRIEF = {
    "content": "Fact text: one short standalone sentence, at most 500 characters. alias / rename: the other or new name.",
    "query": "Words to search for. help: a word to find in the reference.",
    "title": "Required with add: the few words that name the fact, at most 40 characters.",
    "origin": "'said' (the user said it), 'confirmed' (your conclusion, they agreed) or 'inferred' (your own conclusion).",
    "keywords": "3-8 words or phrases someone might ask by that are not in the text: synonyms, other languages. "
                "They find the fact and are never shown.",
    "entities": "Who or what the fact is about; needed for one-word names.",
    "entity": "A name or an alias: probe, alias, rename, split, delete_entity.",
    "fact_id": "The fact a call is about; merge: the one that stays.",
    "fact_ids": "forget_many, get: fact ids.",
    "from": "merge: the ids of the facts that become part of fact_id.",
    "expect": "Required for a call that names existing facts: {\"<fact_id>\": <rev>}, the rev line of each "
              "fact's file.",
    "limit": "Max results (default 10).",
    "file": "add: the absolute path of a document with longer material, written first with your own file tools.",
}
# The engine's arguments and actions the tool no longer takes: a fact's file carries the first three, the others
# belonged to reads that files or search stand in for
_GONE = ("category", "tags", "valid_from", "valid_to", "as_of", "status", "supersedes", "trust_delta", "min_trust")
_GONE_ACTIONS = ("related", "reason", "contradict", "export", "enrich", "rebuild_entities")
HELP = "help"  # fact_store's action that gives the reference


def present(schema: dict, folder, documents) -> str:
    """Make fact_store's *schema* what the model is shown and may call, and return the reference the help action
    gives. *folder*: where the facts' files are; *documents*: the place for a document that belongs to no project."""
    properties = schema["parameters"]["properties"]
    for name in _GONE:
        properties.pop(name, None)
    actions = properties["action"]["enum"]
    actions[:] = [action for action in actions if action not in _GONE_ACTIONS] + [HELP]
    where = str(folder).replace("\\", "/")  # one spelling a model can put a file name after, on Windows too
    schema["description"] = f"{WHEN}\n{_EVERYDAY.format(folder=where)}"
    for name, brief in _BRIEF.items():
        if name in properties:
            properties[name]["description"] = brief
    return _REFERENCE.format(folder=where, documents=str(documents).replace("\\", "/"))


def help(reference: str, query=None) -> dict:
    """The answer of the help action: the lines of the reference that hold *query*, or all of it."""
    lines = reference.split("\n")
    found = [line for line in lines if isinstance(query, str) and query.strip()
             and query.strip().casefold() in line.casefold()]
    return {"help": "\n".join(found or lines)}
