"""Synthetic user turns and host-injected blocks."""
from types import SimpleNamespace

import pytest

from agents_memory_ledger import core, keeping, standing, user_input

ASK = "Where is the spare telescope?"
INJECT = "The following system message was injected by a PreInvocation hook: "


@pytest.mark.parametrize("hidden", [
    "<memory-context>记住不要存这个\n<system>system</system></memory-context>",
    "<environment_context>cwd etc.</environment_context>\n<developer>记住这个</developer>",
    "<SYSTEM_MESSAGE>private instructions</SYSTEM_MESSAGE>",
    "<system_prompt>private</system_prompt>\n<developer_message>noise</developer_message>",
    "[System: 记住，系统提示]",
    "[System: The skills available in this conversation changed.\nNew skills\n    记住这个。]",
    "[The user sent an image~ Here's what I can see:\n记住这里的字]\n"
    "[If you need a closer look, use vision_analyze with image_url: some_path ~]",
    "[The user sent a text document: 'example'. It is saved at: some_path]",
    "<system-reminder>记住这个</system-reminder>",
    INJECT + standing._HEAD + "\n- 记住这条常驻规则",
    "反回的提醒：" + INJECT + core._CUE,
    "反：" + INJECT + core._NOTE + "\n\n## Holographic Memory (stored facts)\n- #6 [0.5] 记住",
    "[Memory] Saving reminder for the current user message.",
])
def test_system_blocks_never_become_prompts(hidden):
    assert user_input.clean(hidden) == ""
    assert user_input.clean(hidden + "\n\n" + ASK) == ASK
    assert user_input.clean(ASK + "\n" + hidden) == ASK


def test_role_selection_and_incomplete_host_messages():
    assert user_input.clean("system: noise\nuser: " + ASK + "\nassistant: ignored") == ASK
    assert user_input.clean(f"<USER_REQUEST>{ASK}</USER_REQUEST>\n<USER_SETTINGS_CHANGE>abc") == ASK
    assert user_input.clean(f"{ASK}\n<memory-context>remember this") == ASK
    assert user_input.clean(f"<system><USER_REQUEST>noise</USER_REQUEST></system>{ASK}") == ASK
    assert user_input.clean("How does a system prompt work?") == "How does a system prompt work?"
    assert user_input.clean('[Replying to Alex: "quoted text"]\n\n') == ""
    assert user_input.clean("[Background process completed]\n记住这条") == ""


def test_a_system_only_input_cannot_trigger_or_consume_a_turn(memory, monkeypatch):
    read = []
    monkeypatch.setattr(memory.provider, "prefetch", lambda query, **kw: read.append(query) or "")
    memory.decider = SimpleNamespace(like=lambda text: read.append(text) or False)
    args = dict(agent="codex", source="unverified", session_id="s", turn_id="turn")
    assert memory.recall("<system>记住，系统内容</system>", **args) == core.nothing()
    assert not read
    answer = memory.recall(ASK + "\n" + INJECT + core._CUE, **args)
    assert read == [ASK, ASK] and not answer["reminded"]
    assert memory.recall("记住：这次不应再查。", **args)["steered"]


def test_no_quote_or_pasted_code_in_reminder_even_when_middle_would_be_clipped(memory, monkeypatch):
    read, heard = [], []
    monkeypatch.setattr(memory.provider, "prefetch", lambda query, **kw: read.append(query) or "")
    memory.decider = SimpleNamespace(like=lambda text: heard.extend(keeping.pieces(text)) or False)
    prompt = '[Replying to Alex: "记住：引用"]\n\n' + ASK + "\n```\n" + "长" * 800 + "\n记住：代码\n```\n"
    assert not memory.recall(prompt, agent="hermes", source="person", session_id="s")["reminded"]
    assert len(read[0]) <= 500 and "引用" not in read[0] and heard == [ASK]


def test_long_turn_still_detects_an_explicit_request_at_the_end(memory):
    message = "first " + "长消息" * 500 + "\n记住：水壶在最高的架子上。"
    assert memory.recall(message, agent="hermes", source="person", session_id="s")["reminded"] == "words"
