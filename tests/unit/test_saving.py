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
                   "这个以后再说吧", "缓存的方案先放一放", "We'll revisit the caching design next week."):
        assert CUE in said(prompt), prompt
    # beside recalled facts it comes after the fence: the fence holds stored facts, which are data
    both = said("Remember that the red umbrella is beside the garden gate, not in the hall.")
    assert "red umbrella is beside" in both and both.index("</memory-context>") < both.index(CUE), both
    for prompt in ("Where is the copper telescope kept?", "周五的例会改到几点？"):
        assert CUE not in said(prompt), prompt
    assert CUE not in said("From now on, write commit messages in English.", source="explicit")  # a read, no message
    assert memory.saving == {"reminded": 8, "added": {"": 3}}  # the three facts the fixture added, under no agent's name
    added = memory.call("fact_store", {"action": "add", "content": "Commit messages are written in English.",
                                       "origin": "said", "title": "Commit language"}, agent="codex", session_id="s")
    assert added["status"] == "added" and memory.saving["added"] == {"": 3, "codex": 1}


def test_the_model_is_shown_a_short_tool_and_given_the_rest_when_it_asks_or_errs(memory):
    """fact_store as the model sees it: when to save, the everyday actions, a few words for each argument. Every
    action and argument is still there; what is said of them in full comes with the help action, and a call that
    gets something wrong is told what, and where the rest is."""
    import json

    store = next(tool for tool in memory.tool_schemas() if tool["name"] == "fact_store")
    arguments = store["parameters"]["properties"]
    assert len(store["description"]) < 1800 and len(json.dumps(store, ensure_ascii=False)) < 6500
    assert all(len(argument.get("description", "")) <= 220 for name, argument in arguments.items() if name != "file")
    assert {"merge", "rebuild_entities", "help"} <= set(arguments["action"]["enum"])
    assert {"keywords", "expect", "trust_delta", "file", "title"} <= arguments.keys()
    whole = memory.call("fact_store", {"action": "help"})["help"]
    assert len(whole) > 8000 and "delete_entity" in whole and "Arguments" in whole
    assert "день рождения" in whole  # the engine's own, longer word on keywords, with its example
    about = memory.call("fact_store", {"action": "help", "query": "MERGE"})["help"]
    assert "merge {fact_id" in about and len(about) < len(whole) / 2
    assert memory.preview("fact_store", {"action": "help"}) is None
    wrong = memory.call("fact_store", {"action": "add", "content": "The pond pump runs at dawn.", "colour": "red"})
    assert wrong["code"] == "invalid" and "no argument colour" in wrong["error"] and "fact_store help" in wrong["error"]
    assert "fact_store help" in memory.call("fact_store", {"action": "polish"})["error"]
