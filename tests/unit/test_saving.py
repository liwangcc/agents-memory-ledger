"""Getting what should be kept into the store. An agent that reaches it over MCP is shown the tools and little else:
it is told when to save at the head of fact_store's description, a message that states something to keep carries a
reminder beside what was recalled for it, and the service counts the reminders and what each agent added. Synthetic
facts in a temporary store."""

CUE = "[Memory] If this message states something worth keeping"


def test_an_agent_is_told_when_to_save_and_reminded_in_the_turn(memory):
    store = next(tool for tool in memory.tool_schemas() if tool["name"] == "fact_store")
    assert store["description"].startswith("Save without being asked, in the same turn")
    assert "needs no approval" in store["description"] and "Do not ask whether to save" in store["description"]

    def said(prompt, source="person"):
        return memory.recall(prompt, agent="codex", session_id="s", source=source)["context"]

    for prompt in ("以后提交信息都用英文写", "From now on, write commit messages in English.",
                   "记住：发布前要先跑集成测试", "I prefer tabs over spaces in Go files.",
                   "这个以后再说吧", "缓存的方案先放一放", "We'll come back to this next week."):
        assert CUE in said(prompt), prompt
    # beside recalled facts it comes after the fence: the fence holds stored facts, which are data
    assert CUE not in said("我更习惯用 pnpm，不用 npm", source="explicit") and CUE in said("我更习惯用 pnpm，不用 npm")
    both = said("Remember that the red umbrella is beside the garden gate, not in the hall.")
    assert "red umbrella is beside" in both and both.index("</memory-context>") < both.index(CUE), both
    # nor the words that talk about code and about the task at hand is full of: where a sidecar embeds, the
    # message's meaning tells (keeping.py)
    for prompt in ("Where is the copper telescope kept?", "周五的例会改到几点？", "升级以后还是每次都超时",
                   "别忘了跑测试", "不要再重试了", "I like this approach, it fails every time though.",
                   "我偏好的主题在哪里改？", "Do you remember which file we changed?",
                   "Remember to run the linter on this one."):
        assert CUE not in said(prompt), prompt
    assert CUE not in said("From now on, write commit messages in English.", source="explicit")  # a read, no message
    # the three facts the fixture added, under no agent's name; no sidecar here, so the word list alone reminded
    assert memory.saving == {"reminded": 9, "by_meaning": 0, "added": {"": 3}}
    added = memory.call("fact_store", {"action": "add", "content": "Commit messages are written in English.",
                                       "origin": "said", "title": "Commit language"}, agent="codex", session_id="s")
    assert added["status"] == "added" and memory.saving["added"] == {"": 3, "codex": 1}


def test_the_model_is_shown_a_short_tool_and_given_the_rest_when_it_asks_or_errs(memory):
    """fact_store as the model sees it: when to save, the actions files do not stand in for, where the facts' files
    are, a few words for each argument. The arguments only the engine's other actions took are gone, and the reads
    files stand in for; the actions that change a fact by id stay for an agent without file tools. What is said in
    full comes with the help action, and a call that gets something wrong is told what, and where the rest is."""
    import json

    store = next(tool for tool in memory.tool_schemas() if tool["name"] == "fact_store")
    arguments, folder = store["parameters"]["properties"], str(memory.data_dir / "facts").replace("\\", "/")
    assert len(store["description"]) < 1900 and len(json.dumps(store, ensure_ascii=False)) < 4200
    assert f"{folder}/N.md" in store["description"]
    assert all(len(argument.get("description", "")) <= 160 for argument in arguments.values())
    assert set(arguments) == {"action", "content", "query", "title", "origin", "keywords", "entities", "entity",
                              "fact_id", "fact_ids", "expect", "limit", "file", "from"}
    actions = set(arguments["action"]["enum"])
    assert {"search", "add", "forget", "standing", "help", "merge", "history", "revert", "probe", "alias"} <= actions
    assert {"change", "correct", "end", "update", "get", "list"} <= actions  # for an agent without file tools
    assert not {"related", "reason", "contradict", "export", "enrich", "rebuild_entities"} & actions
    whole = memory.call("fact_store", {"action": "help"})["help"]
    assert "Fact files" in whole and folder in whole and "delete_entity" in whole and "Without file tools" in whole
    about = memory.call("fact_store", {"action": "help", "query": "MERGE"})["help"]
    assert "merge {fact_id" in about and len(about) < len(whole) / 2
    gone = memory.call("fact_store", {"action": "add", "content": "The pond pump runs at dawn.", "title": "Pond pump",
                                      "category": "tool"})
    assert gone["code"] == "invalid" and "no argument category" in gone["error"]
    assert memory.call("fact_store", {"action": "reason", "entities": ["Pond"]})["code"] == "invalid"
    assert memory.preview("fact_store", {"action": "help"}) is None
    wrong = memory.call("fact_store", {"action": "add", "content": "The pond pump runs at dawn.", "colour": "red"})
    assert wrong["code"] == "invalid" and "no argument colour" in wrong["error"] and "fact_store help" in wrong["error"]
    assert "fact_store help" in memory.call("fact_store", {"action": "polish"})["error"]
