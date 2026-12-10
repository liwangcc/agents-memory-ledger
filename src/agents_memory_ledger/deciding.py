"""Whether a message states something to keep, asked of a decision model: one that answers a yes/no question with a
probability and writes nothing (the System One protocol: Alibaba's decision-model, a local server of an open one).
Optional, and off until memory.toml names an endpoint ([models.decision]). Where one is named it is asked in place
of the library (keeping.py), which stays for when it gives no answer. Like the library it only says when the model
at work is reminded to save (core._CUE); what is saved, and whether, stays that model's to decide.

Each sentence the person wrote is asked on its own, all of them at once: asked whole, a message that states
something to keep between a question and pasted text is taken for the question (measured, beside BAR).

What leaves the machine when the endpoint is not a local one: the sentences of the person's message, without what
was pasted with it, and nothing of a message that holds a credential (core._meant). The key is read from the
environment, never from memory.toml.

    python benchmarks/decide.py MODEL ... FILE    how a model tells the messages of a holdout file apart, by the
                                                  probability it gives: what to set [models.decision] threshold by"""
from __future__ import annotations

import http.client
import json
import os
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from . import keeping

# The question used to decide whether to send a reminder. The threshold was measured with
# these words: change them and it is measured again.
QUESTION = ("Does this message from a user to their assistant state something the user will want known in later "
            "sessions: a preference or a rule of theirs, a decision, a correction, a fact about themselves, their "
            "people or their projects, or something they put off for later? A question, a task for this turn only, "
            "and an instruction about this one reply do not.")
# The probability of yes from which a sentence brings the reminder, where memory.toml sets none. Measured 2026-12-08
# with the command above on Alibaba's decision-model, over three files (benchmarks/keeping-holdout.txt, the one of
# 2026-12-07 and keeping-statements.txt): at 0.4 it reminded for 65 of 67 messages to keep and none of 67 ordinary
# ones (at 0.5 for 61, at 0.3 for 66 and one ordinary). The highest ordinary sentence read 0.32, a passing remark
# about the day's work. Asked a message whole instead: for 59 of 67 at 0.4, the six lost all of the kind above.
# The library reminded for 47 of the same 67.
# shortcut: a bar for one model. Others spread their probabilities otherwise (an open 0.8B one needed 0.5 to 0.7 and
# told far less apart): measure the one in use with the command and set the threshold by that.
BAR = 0.4
_SECONDS = 1.0  # for all the answers of a message: one took a quarter of a second over the network (2026-12-08)
_PAUSE = 60.0  # how long an endpoint that failed is left alone, the library asked meanwhile
_FAILED = (OSError, ValueError, KeyError, TypeError, http.client.HTTPException)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):  # the key goes to the host that was named, and no further
        return None


class Decider:
    """One endpoint that speaks System One: *url*/systemone, asked as *model* with *key* (none: a local server)."""

    def __init__(self, url: str, model: str, key: str, bar: float = BAR):
        self._url, self._model, self._key, self._bar = url.rstrip("/") + "/systemone", model, key, bar
        local = urllib.parse.urlsplit(url).hostname in ("127.0.0.1", "localhost", "::1")
        # a local server is not reached through the system's proxy
        self._opener = urllib.request.build_opener(_NoRedirect, *([urllib.request.ProxyHandler({})] if local else []))
        self._pool = ThreadPoolExecutor(2 * keeping._EACH_END, thread_name_prefix="deciding")
        self._again = 0.0  # time.monotonic() until which the endpoint is not asked, after it failed

    def _yes(self, sentence: str) -> float:
        """The probability that *sentence* states something to keep; raises what the request raises."""
        body = {"model": self._model, "state": sentence,
                "questions": {"keep": {"type": "noul", "instructions": QUESTION}}}
        request = urllib.request.Request(
            self._url, json.dumps(body, ensure_ascii=False).encode("utf-8"),
            {"Content-Type": "application/json", **({"Authorization": f"Bearer {self._key}"} if self._key else {})})
        with self._opener.open(request, timeout=_SECONDS) as answer:
            said = json.load(answer)["answers"]["keep"]["noul"]
        if type(said) not in (int, float) or not 0 <= said <= 1:
            raise ValueError("the answer is no probability")
        return float(said)

    def like(self, prompt: str) -> bool | None:
        """Does a sentence of *prompt* state something to keep, by this model? None: it was not asked (left alone
        after a failure) or gave no answer of use in time, and the library is asked instead."""
        if time.monotonic() < self._again:
            return None
        sentences = keeping.pieces(prompt)
        if not sentences:
            return False
        try:  # a sentence still on its way when the time is up ends by its own timeout, unwaited for
            return max(self._pool.map(self._yes, sentences, timeout=_SECONDS)) >= self._bar
        except _FAILED:
            self._again = time.monotonic() + _PAUSE
            return None


def of(values: dict, environ=os.environ) -> Decider | None:
    """The decision model memory.toml names ([models.decision] of *values*), or None: it names none."""
    named = values["models"]["decision"]
    if not named["url"]:
        return None
    return Decider(named["url"], named["model"], environ.get(named["key_env"], ""), named["threshold"])
