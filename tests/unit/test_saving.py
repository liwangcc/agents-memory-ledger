"""The tool describes recall and saving reminders. A message that states something to keep carries a reminder
beside what was recalled for it, and the service counts the reminders and what each agent added. Synthetic facts
in a temporary store."""

CUE = "[Memory] If this message states something worth keeping"


def test_model_free_reminders_recognize_durable_preferences_in_other_languages(memory):
    examples = (
        "Yo prefiero los informes en español.", "Je préfère les dates en format ISO.",
        "Ich bevorzuge kurze Antworten.", "Eu prefiro respostas em português.",
        "Я предпочитаю краткие ответы.", "今後は日本語で答えてください。", "앞으로는 한국어로 답해 주세요.",
        "Mulai sekarang gunakan bahasa Indonesia.", "أنا أفضل الإجابات القصيرة.", "จำไว้ว่าให้ตอบเป็นภาษาไทย",
    )
    turn = {"agent": "test", "session_id": "language", "source": "person"}
    for prompt in examples:
        assert memory.recall(prompt, **turn)["reminded"] == "words", prompt
        assert not memory.recall("Explain this example.\n```\n" + prompt + "\n```", **turn)["reminded"]
    assert memory.status()["database"]["facts"] == 3


def test_an_agent_is_told_about_recall_and_reminded_in_the_turn(memory):
    store = next(tool for tool in memory.tool_schemas() if tool["name"] == "fact_store")
    introduction = store["description"].splitlines()[0]
    assert "automatically recalls" in introduction and "conversation context" in introduction
    assert "[Memory] reminder" in introduction and "decide in that turn whether to save" in introduction
    assert "Ask before saving sensitive personal information" in introduction
    # what not to keep, and a fact revised rather than added again: said here once, for every agent
    assert all(word in introduction for word in ("deploy versions", "interim experiment", "task progress",
                                                 "git history", "this turn only"))
    assert "instead of adding another; search first" in store["description"]
    whole = memory.call("fact_store", {"action": "help"})["help"]
    assert ".md document" in whole and "put off for later" in whole and "where it stands" not in whole
    # nothing else says to save or rate unasked, or says what to save another way: not fact_feedback, nor the
    # engine's lines in Hermes' system prompt
    feedback = next(tool for tool in memory.tool_schemas() if tool["name"] == "fact_feedback")
    assert feedback["description"].startswith("Rate a recalled fact by what the user says of it")
    prompt = memory.system_prompt()
    assert "fact_store search" in prompt and not any(line in prompt for line in (
        "even in passing", "Rate recalled", "Store durable facts", "no longer true", "instead of adding another"))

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
                   "我偏好的主题在哪里改？", "我习惯性地按了回车。", "Do you remember which file we changed?",
                   "Remember to run the linter on this one."):
        assert CUE not in said(prompt), prompt
    # nor words in what was pasted with the message: a note that says "remember" is not the person saying so
    assert CUE not in said("Which step fails in this note?\n    Remember that the valve stays open.\nOnly the number.")
    assert CUE not in said("这张便条里写的是几点？\n```\n记住带上钥匙，三点见。\n```")
    assert CUE in said("这是报错：\n    Traceback (most recent call last):\n从现在起提交信息都用英文写")
    assert CUE not in said("From now on, write commit messages in English.", source="explicit")  # a read, no message
    # the answer says whether it reminded, for the service's log
    assert [memory.recall(prompt, agent="codex", session_id="t", source="person")["reminded"]
            for prompt in ("这个以后再说吧", "别忘了跑测试", "")] == ["words", "", ""]
    # the three facts the fixture added, under no agent's name; no sidecar here, so the word list alone reminded
    assert memory.saving == {"reminded": 11, "by_meaning": 0, "by_adapter": 0, "by_decision": 0, "added": {"": 3}}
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
