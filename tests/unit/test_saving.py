"""The tool describes recall and everyday fact operations, and the service counts what each agent added.
Synthetic facts in a temporary store."""


def test_an_agent_is_told_about_recall_and_saving_guidance(memory):
    store = next(tool for tool in memory.tool_schemas() if tool["name"] == "fact_store")
    introduction = store["description"].splitlines()[0]
    assert "automatically recalls" in introduction and "conversation context" in introduction
    # it sends nobody off to save: when to is for a reminder in the turn alone (the user, 2026-12-11)
    assert "[Memory] reminder" in introduction and "decide in that turn whether to save" in introduction
    assert "Ask before saving sensitive personal information" in introduction
    # what not to keep, and a fact revised rather than added again: said here once, for every agent
    assert all(word in introduction for word in ("deploy versions", "interim experiment", "task progress",
                                                 "git history", "this turn only"))
    assert "instead of adding another; search first" in store["description"]
    whole = memory.call("fact_store", {"action": "help"})["help"]
    assert ".md document" in whole and "put off for later" in whole and "where it stands" not in whole
    feedback = next(tool for tool in memory.tool_schemas() if tool["name"] == "fact_feedback")
    assert feedback["description"].startswith("Rate a recalled fact by what the user says of it")
    prompt = memory.system_prompt()
    assert "fact_store search" in prompt and not any(line in prompt for line in (
        "even in passing", "Rate recalled", "Store durable facts", "no longer true", "instead of adding another"))
    assert memory.saving == {"added": {"": 3}}
    added = memory.call("fact_store", {"action": "add", "content": "Commit messages are written in English.",
                                       "origin": "said", "title": "Commit language"}, agent="codex", session_id="s")
    assert added["status"] == "added" and memory.saving["added"] == {"": 3, "codex": 1}


def test_the_model_is_shown_a_short_tool_and_given_the_rest_when_it_asks_or_errs(memory):
    """The description covers everyday fact operations. Help gives complete call arguments."""
    import json

    store = next(tool for tool in memory.tool_schemas() if tool["name"] == "fact_store")
    parameters = store["parameters"]
    arguments = parameters["properties"]
    assert len(store["description"]) < 1000 and len(json.dumps(store, ensure_ascii=False)) < 3000
    assert "get to read facts by ID" in store["description"] and "change or correct" in store["description"]
    assert "shows their text and rev" in store["description"]  # a search is a read: no get after it
    assert parameters["additionalProperties"] is False
    assert "full fact as it is now" in arguments["content"]["description"]
    # Gemini wrote how a fact changed into 7 of 52 texts without this, 0 of 52 with it (training/runs/snapshot-20261222)
    assert "Write only what holds now" in store["description"]
    assert "tasks where it applies" in arguments["keywords"]["description"]  # what a task's message is found by
    assert "Required for get" in arguments["fact_ids"]["description"]
    assert '{"42": 7}' in arguments["expect"]["description"]
    assert all(len(argument.get("description", "")) <= 160 for argument in arguments.values())
    assert set(arguments) == {"action", "content", "query", "title", "origin", "keywords", "entities", "entity",
                              "fact_id", "fact_ids", "expect", "limit", "file", "from"}
    actions = set(arguments["action"]["enum"])
    assert {"search", "add", "forget", "standing", "help", "merge", "history", "revert", "probe", "alias"} <= actions
    assert {"change", "correct", "end", "update", "get", "list"} <= actions
    assert not {"related", "reason", "contradict", "export", "enrich", "rebuild_entities"} & actions
    whole = memory.call("fact_store", {"action": "help"})["help"]
    assert "get {fact_ids}" in whole and "delete_entity" in whole
    assert "nothing on how it changed" in whole and "A ban, or a thing that ended and is still asked about" in whole
    assert "file tools" not in store["description"] + whole and "/N.md" not in whole
    about = memory.call("fact_store", {"action": "help", "query": "MERGE"})["help"]
    assert "merge {fact_id" in about and len(about) < len(whole) / 2
    gone = memory.call("fact_store", {"action": "add", "content": "The pond pump runs at dawn.", "title": "Pond pump",
                                      "category": "tool"})
    assert gone["code"] == "invalid" and "unknown argument" in gone["error"]
    assert memory.call("fact_store", {"action": "reason", "entities": ["Pond"]})["code"] == "invalid"
    assert memory.preview("fact_store", {"action": "help"}) is None
    wrong = memory.call("fact_store", {"action": "add", "content": "The pond pump runs at dawn.", "colour": "red"})
    assert wrong["code"] == "invalid" and "unknown argument" in wrong["error"] and "colour" not in wrong["error"] and "fact_store help" in wrong["error"]
    assert "fact_store help" in memory.call("fact_store", {"action": "polish"})["error"]
