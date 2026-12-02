"""One synthetic session played against a provider object: the standalone engine's, or the same two plugins loaded
by Hermes (hermes_baseline.py). Recall blocks, tool answers, gate previews and history must come out the same."""
from __future__ import annotations

import json
import re

FACTS = [
    ("The red umbrella is beside the garden gate.", ["umbrella"]),
    ("The copper telescope is in the cedar cabinet.", ["telescope", "stargazing"]),
    ("Marta Lindqvist runs the Thursday pottery class at the harbour studio.", ["pottery", "class"]),
    ("The harbour studio closes at nine on weekdays.", ["studio hours"]),
    ("周五的例会改到下午三点，在二楼会议室。", ["例会", "会议"]),
    ("温室的备用钥匙放在蓝色花盆下面。", ["钥匙", "温室"]),
    ("The sailing club invoice for the spring season is 480 euros.", ["invoice", "sailing"]),
    ("Old Bram keeps the lighthouse logbook in the green tin box.", ["logbook"]),
]
SEARCHES = ["red umbrella", "pottery class harbour", "温室 钥匙", "例会几点", "quantum chromodynamics"]
# (session, message): repeats inside one session meet the repeat window, the same message elsewhere does not
TURNS = [
    ("a", "Where is the red umbrella beside the garden gate?"),
    ("a", "Where is the red umbrella beside the garden gate?"),
    ("b", "Where is the red umbrella beside the garden gate?"),
    ("a", "你好"),
    ("a", "周五的例会改到几点，在哪个会议室？"),
    ("a", "Who runs the Thursday pottery class and when does the harbour studio close?"),
    ("b", "温室的备用钥匙放在哪里？"),
    ("b", "How much is the sailing club invoice for the spring season?"),
    ("b", "What is the capital of a country nobody mentioned?"),
]
# the clock, the store path, and who opened the provider (its session and platform label)
_VOLATILE = {"created_at", "updated_at", "rule_key", "_approved_snapshot", "session_id", "platform"}
_STAMP = re.compile(r"\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}:\d{2})?")


def _plain(value):
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items() if k not in _VOLATILE}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    if isinstance(value, float):
        return round(value, 6)
    return _STAMP.sub("<time>", value) if isinstance(value, str) else value


def run(provider) -> list:
    log = []

    def call(**args) -> dict:
        out = json.loads(provider.handle_tool_call("fact_store", args))
        log.append({"call": _plain(args), "answer": _plain(out)})
        return out

    def gate(**args) -> dict | None:
        directive = provider._gate("fact_store", args, session_id="parity")
        log.append({"gate": _plain(args), "directive": _plain(directive)})
        return directive

    ids = [call(action="add", content=text, keywords=keywords, origin="said")["fact_id"] for text, keywords in FACTS]
    umbrella, telescope, pottery, studio, meeting, key, invoice, logbook = ids
    for query in SEARCHES:
        call(action="search", query=query)
    for session, message in TURNS:
        provider.on_turn_start(0, message)
        log.append({"recall": message, "session": session,
                    "block": _plain(provider.prefetch(message, session_id=f"parity:{session}"))})

    # what asks first, and what runs unasked
    gate(action="add", content="The boathouse is painted white.", origin="said")
    gate(action="update", fact_id=key, keywords=["钥匙", "温室", "花盆"])
    gate(action="update", fact_id=key, keywords=["钥匙"])
    gate(action="change", fact_id=umbrella, content="The red umbrella is in the hallway.")
    gate(action="end", fact_id=studio)
    gate(action="merge", fact_id=pottery, **{"from": [studio]})
    gate(action="forget", fact_id=999)

    # history of a rewrite, a correction and a merge
    call(action="change", fact_id=umbrella, content="The red umbrella is in the hallway.")
    call(action="correct", fact_id=invoice, content="The sailing club invoice for the spring season is 520 euros.")
    call(action="history", fact_id=umbrella)
    call(action="history", fact_id=invoice)
    call(action="merge", fact_id=pottery, **{"from": [studio]})
    call(action="search", query="harbour studio closes")
    provider.on_turn_start(0, "Where is the red umbrella now?")
    log.append({"recall": "Where is the red umbrella now?", "session": "c",
                "block": _plain(provider.prefetch("Where is the red umbrella now?", session_id="parity:c"))})

    # deletions run on the snapshot their preview was bound to
    one = gate(action="forget", fact_id=logbook)
    call(**one["approved_args"])
    many = gate(action="forget_many", fact_ids=[telescope, meeting])
    call(**many["approved_args"])
    call(action="forget_many", fact_ids=[key, invoice])  # no preview: refused
    call(action="list")
    return log
