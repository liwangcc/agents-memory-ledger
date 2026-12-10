"""Prompt bodies for the sidecar and its Qwen3 adapter trainer."""

import ast
from pathlib import Path


def sidecar_literals():
    # Importing the standalone server would configure its cache, proxy and database.
    names = {"_JUDGE_HEAD", "_JUDGE_READINGS", "_JUDGE_TAIL"}
    source = Path(__file__).with_name("managed_server.py").read_text(encoding="utf-8")
    found = {
        n.targets[0].id: ast.literal_eval(n.value)
        for n in ast.parse(source).body
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in names
    }
    return found["_JUDGE_HEAD"], found["_JUDGE_READINGS"], found["_JUDGE_TAIL"]


def pair_prefix(head, instruction, query):
    return f"{head}<Instruct>: {instruction}\n<Query>: {query}\n<Document>: "


def keep_prefix(head):
    # Freeze the meaning of deciding.QUESTION in this adapter's prompt.
    return pair_prefix(
        head,
        "Does the user's message state a preference, rule, decision, correction, fact about the user, "
        "their people or projects, or a deferred task that their assistant should remember in later sessions? "
        "A question, a task for this turn alone, or an instruction about this reply does not qualify.",
        "Does the sentence in the document contain something the user would want remembered in a later session?",
    )
