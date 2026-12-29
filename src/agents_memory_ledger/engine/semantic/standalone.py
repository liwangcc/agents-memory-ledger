"""Bare-base standalone check for weak negative-logit automatic recalls.

Short generic follow-ups ("再检查一遍", "double check this", "可以，按你说的改") name nothing in long-term memory, yet
the fact closest by cosine still gets the rank-0 probability bonus and crosses the display bar on a negative judge logit
(often -2 to -5). Hosts without the agent's last reply cannot run said_before.doubted; hosts with it still miss 50-90%
of short follow-ups because cosine(message, reply) falls below said_before.NEAR (0.55).

When an automatic turn produces weak negative-logit hits that said_before.doubted did not already check, this module
asks the bare Instinct 2B base (adapter temporarily switched off under the server's inference lock, zero extra VRAM)
whether the message itself stands on its own. Context-dependent messages (score < CUT) revoke weak hits under
ALONE_STRICT when there is no prior reply, or re-score those hits behind the prior reply in the same request (adapter
back on) and revoke those under LOW. Runs only on the small fraction of turns with weak negative-logit hits, and is
strictly fail-safe: any error leaves the recall intact.

Note: managed_server.py also imports this file directly in an isolated model runtime (python -I) where the
agents_memory_ledger package is not on sys.path, so top-level imports stay within the standard library.
"""
from __future__ import annotations

import importlib
import logging
import math
import re
import time

logger = logging.getLogger(__name__)

# (judge profile, adapter SHA-256) -> bare-2B standalone logit below which a message is treated as context-dependent. The base's
# own reading: the same for every adapter, but an adapter that is not listed has no such check. ALONE_STRICT, the 0 and LOW below
# are of the adapter's readings on the shipped one's scale (instinct.SCALE).
CUT = {("instinct-2b-int8", "3947ae4f25ac403316082b3ba9521a5969d6bf2954dc83f7c2701550b91b2fa2"): -0.10,
    ("instinct-2b-int8", "993dabe341f1afb4a11065269626eae4c9a550105da0136138b589a8f87068a4"): -0.1,
    ("instinct-2b-int8", "993dabe341f1afb4a11065269626eae4c9a550105da0136138b589a8f87068a4 long"): -0.1}
# Without a prior reply, only weak hits whose own judge logit is under ALONE_STRICT are revoked: borderline near-zero
# hits [-0.50, -0.06] stay, while generic follow-up false positives (typically -0.75 to -5.25) are dropped.
ALONE_STRICT = -0.70
# With a prior reply whose cosine to the message is under said_before.NEAR, re-score behind the reply and drop below LOW.
LOW = -4.0
MAX_CHARS = 1000
_INSTINCT = ("instinct-2b-bf16", "instinct-2b-int8")
_MARK = re.compile(r"<\|[^<>|\s]{1,40}\|>")
_INST = (
    "You are filtering user messages before searching a long-term memory store WITHOUT seeing previous turns. "
    "Answer 'yes' if the message itself mentions a concrete subject, entity, domain, task, or specific question "
    "that makes searching long-term memory meaningful on its own. Answer 'no' if the message is only a short "
    "follow-up, approval, reaction, or generic command ('check again', 'run it', 'do that', 'looks good', "
    "'make it shorter') that cannot identify any specific memory without prior context."
)
_QUERY = "Is this message specific enough on its own to search long-term memory without prior conversation?"


def _sibling(name: str):
    return importlib.import_module(f".{name}", __package__) if __package__ else importlib.import_module(name)


def _plain(text: str) -> str:
    return _MARK.sub(" ", text[:MAX_CHARS]).encode("utf-8", "replace").decode()


def _finite_num(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def health(state: dict, profile: str) -> dict:
    ready = (state.get("judge") is not None and bool(state.get("judge_adapter_sha256"))
             and state.get("device") == "cuda" and profile in _INSTINCT)
    return {"standalone": ready}


def score(state: dict, query: str, head: str, tail: str) -> float:
    """Bare-base Instinct 2B yes-minus-no logit for whether *query* stands on its own. Caller holds LOCK."""
    judge = state.get("judge")
    if not judge or not state.get("judge_adapter_sha256"):
        raise ValueError("No standalone judge")
    tok, model, yes, no, dev = judge
    wide_judge = _sibling("wide_judge")
    pref = _sibling("reranker_prompt").pair_prefix(head, _INST, _QUERY)
    text = pref + _plain(query) + tail
    use_one_pass = bool(state.get("one_pass"))
    has_open = has_left = False
    saved_open = saved_left = None
    if use_one_pass:
        one_pass = _sibling("one_pass")
        cache = state.setdefault("standalone_cache", {})
        if cache.get("pref") != pref or cache.get("model") is not model:
            cache.clear()
            cache.update(pref=pref, model=model, ids=tok([pref], add_special_tokens=False)["input_ids"][0], left={})
        has_open, has_left = hasattr(model, "recall_opening"), hasattr(model, "recall_left")
        saved_open, saved_left = getattr(model, "recall_opening", None), getattr(model, "recall_left", None)
    try:
        wide_judge.switch(model, False)
        if use_one_pass:
            model.recall_opening, model.recall_left = cache["ids"], cache["left"]
            ids = tok([text], add_special_tokens=False)["input_ids"]
            lg = one_pass.logits(model, ids)
            val = float((lg[0, yes] - lg[0, no]).item())
        else:
            import torch

            with torch.inference_mode():
                enc = tok([text], return_tensors="pt", add_special_tokens=False)
                if dev != "cpu":
                    enc = {k: v.to(dev) for k, v in enc.items()}
                lg = model(**enc).logits[0, -1]
                val = float((lg[yes] - lg[no]).item())
    finally:
        if use_one_pass:
            if has_open:
                model.recall_opening = saved_open
            elif hasattr(model, "recall_opening"):
                delattr(model, "recall_opening")
            if has_left:
                model.recall_left = saved_left
            elif hasattr(model, "recall_left"):
                delattr(model, "recall_left")
        wide_judge.switch(model, True)
    if not math.isfinite(val):
        raise ValueError("Bad standalone score")
    return val


def _cut(identity: dict) -> float | None:
    return CUT.get((identity.get("judge_profile"), identity.get("judge_adapter_sha256")))


def doubted(provider, query: str, weakly, read: dict[int, float], near, identity: dict, health_info: dict,
            seconds: float) -> set[int]:
    """Which weak negative-logit hits from an automatic turn to revoke when bare Instinct 2B judges *query* as
    context-dependent. Skipped on explicit searches, older sidecars without /standalone, turns already checked by
    said_before.doubted (before present and near >= NEAR), slow/backed-off judges, or any failure."""
    cut = _cut(identity)
    if not (getattr(provider._turn, "message", "") and cut is not None and health_info.get("standalone")
            and time.monotonic() >= max(provider._judge_slow, provider._no_second_look) and seconds >= .15):
        return set()
    from agents_memory_ledger import lifecycle
    from . import said_before

    held = getattr(provider._turn, "before", None)
    if held and isinstance(near, float) and near >= said_before.NEAR:
        return set()
    try:
        cap = 0.0 if held else ALONE_STRICT
        some = [i for i in weakly() if read.get(i, 0.0) < cap]
        if not some:
            return set()
        body = {"query": query, "cut": cut}
        if held:
            body.update(before=held[0], ids=some, min_trust=provider._sem_min_trust)
        with provider.waiting():
            answer = (provider.transport or provider._request)("/standalone", body, seconds)
        val = answer.get("score") if isinstance(answer, dict) else None
        if not _finite_num(val) or val >= cut:
            return set()
        if not held:
            return set(some)
        rows = answer.get("facts")
        if not isinstance(rows, list):
            return set()
        return {r["fact_id"] for r in rows
                if isinstance(r, dict) and _finite_num(r.get("strict")) and r["strict"] < LOW} & set(some)
    except Exception as e:  # noqa: BLE001 - what the message found alone stands
        provider._no_second_look = time.monotonic() + said_before.WAITS
        logger.debug("holographic-semantic: standalone check skipped (%s)", lifecycle.failed(e))
        return set()
