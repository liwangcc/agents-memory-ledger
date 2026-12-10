"""Whether a message states something to keep, asked of the reminder adapter the sidecar holds on its judge's base
(models/keep-lora, [models.reminder] adapter): each sentence the person wrote gets the probability that it does, and
one at BAR is enough. Asked where the sidecar says it holds one (CUDA only), in place of the library (keeping.py),
which stays for when it gives no answer. Like the library it only says when the model at work is reminded to save
(core._CUE); what is saved, and whether, stays that model's to decide. Nothing leaves the machine."""
from __future__ import annotations

import http.client
import time

from . import keeping

# Measured 2026-12-09 at this bar, on 50 messages to keep and 50 ordinary ones nothing had been tuned by: reminded for
# 50 and 3, the library for 29 and 14 (docs/TRAINING-RESULTS.md, K-A5).
# shortcut: the bar of one adapter; measure another the same way before it replaces this one.
BAR = 0.5
_PAUSE = 60.0  # how long a sidecar that failed is left alone, the library asked meanwhile
_FAILED = (OSError, ValueError, KeyError, TypeError, http.client.HTTPException)


class Adapter:
    """*ask*(sentences, seconds): the probability for each sentence, or it raises."""

    def __init__(self, ask):
        self._ask = ask
        self._again = 0.0  # time.monotonic() until which the sidecar is not asked, after it failed

    def like(self, prompt: str, seconds: float) -> bool | None:
        """Does a sentence of *prompt* state something to keep, by the adapter? None: it was not asked (left alone
        after a failure) or gave no answer of use in time, and the library is asked instead."""
        if time.monotonic() < self._again:
            return None
        sentences = keeping.pieces(prompt)
        if not sentences:
            return False
        try:
            scores = self._ask(sentences, seconds)
            if len(scores) != len(sentences):
                raise ValueError("the sidecar did not give a probability for each sentence")
            return max(map(float, scores)) >= BAR
        except _FAILED:
            self._again = time.monotonic() + _PAUSE
            return None
