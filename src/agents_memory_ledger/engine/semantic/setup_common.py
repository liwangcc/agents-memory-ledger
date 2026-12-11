"""A sentence in the language a person reads the engine's approvals in."""
from __future__ import annotations


def message(en: str, zh: str) -> str:
    from agents_memory_ledger.host import get_language

    return zh if get_language() == "zh" else en
