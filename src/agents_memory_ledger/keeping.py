"""Whether a message reads like one that states something to keep, told by meaning: each of its sentences is compared,
through the store's own embedding model (the sidecar), with a library of such messages and of ordinary ones
(keeping.txt), and it does when one sentence is closer to the first kind. It only says when the model at work is
reminded to save (core._CUE); what is saved, and whether, stays that model's to decide. Until the sidecar has embedded
the library nothing reads so, and the word list (core._KEEPS) is all there is.

    python -m agents_memory_ledger.keeping [--data-dir DIR]    how well the library's lines tell each other apart on
                                                               the embedding model in use (its sidecar must be up)"""
from __future__ import annotations

import argparse
import http.client
import re
import sys
import threading
import time
from pathlib import Path

try:
    import numpy as np
except ImportError:  # the engine runs without it too: then only the word list reminds
    np = None

FILE = Path(__file__).with_name("keeping.txt")
# How much closer to a line to keep than to an ordinary one a sentence must be. Measured 2026-12-07 with the command
# above, each line against the others, on bge-m3: at 0.00 / 0.02 / 0.05 the word list and the library together
# reminded for 62 / 57 / 55 of 65 lines to keep, and the library for 5 / 2 / 1 of 59 ordinary ones. A message is
# compared sentence by sentence, so the ordinary ones add up: 0.02, not 0.
# shortcut: one margin for every embedding model, measured on bge-m3; run the command on another and set it by that
MARGIN = 0.02
# where a sentence ends; its closing mark stays with it: a question mark is much of what makes a question one
_SPLIT = re.compile(r"(?<=[。！？!?；;])|\n+|(?<=\.)\s+")
_SHORTEST, _LONGEST = 4, 200  # characters: a shorter sentence is not compared, a longer one is cut
_EACH_END = 6  # of a message with more sentences, those at its start and at its end are compared (pasted text between)
_BATCH = 16  # library lines per request: a recall's own request to the sidecar waits for one batch at most
_LOAD_SECONDS, _PAUSE = 30.0, 60.0  # what a batch may take (a CPU); how long a sidecar that failed is left alone
_FAILED = (OSError, ValueError, KeyError, TypeError, http.client.HTTPException)


def lists(text: str | None = None) -> tuple[list[str], list[str]]:
    """(the messages that state something to keep, the ordinary ones) of keeping.txt, or of *text*."""
    found: dict = {"[keep]": [], "[plain]": []}
    into = None
    for line in (FILE.read_text(encoding="utf-8") if text is None else text).splitlines():
        line = line.strip()
        if line in found:
            into = found[line]
        elif line and not line.startswith("#") and into is not None:
            into.append(line)
    return found["[keep]"], found["[plain]"]


def pieces(prompt: str) -> list[str]:
    """The sentences of a message that are compared."""
    found = [piece.strip()[:_LONGEST] for piece in _SPLIT.split(prompt)]
    found = [piece for piece in found if len(piece) >= _SHORTEST]
    return found if len(found) <= 2 * _EACH_END else found[:_EACH_END] + found[-_EACH_END:]


class Library:
    """The library as the embedding model in use reads it. *embed*(texts, seconds): their unit vectors, or it raises."""

    def __init__(self, embed):
        self._embed = embed
        self.vectors = None  # (of the lines to keep, of the ordinary ones), once the sidecar has embedded them
        self._loading: threading.Thread | None = None
        self._again = 0.0  # time.monotonic() until which the sidecar is not asked, after it failed

    def load(self) -> None:
        """Embed the library, a batch at a time; raises what a request raises."""
        keep, plain = lists()
        lines = keep + plain
        got = np.asarray([vector for start in range(0, len(lines), _BATCH)
                          for vector in self._embed(lines[start:start + _BATCH], _LOAD_SECONDS)], dtype="float32")
        if got.ndim != 2 or len(got) != len(lines):
            raise ValueError("the sidecar did not give a vector for each line")
        self.vectors = got[:len(keep)], got[len(keep):]

    def _loaded(self) -> None:
        try:
            self.load()
        except _FAILED:
            self._again = time.monotonic() + _PAUSE

    def like(self, prompt: str, seconds: float) -> bool:
        """Is a sentence of *prompt* closer, by MARGIN, to a line to keep than to any ordinary one? False as well
        while the library is being embedded (started here, in the background) and after the sidecar failed."""
        if np is None or time.monotonic() < self._again:
            return False
        if self.vectors is None:
            if self._loading is None or not self._loading.is_alive():
                self._loading = threading.Thread(target=self._loaded, daemon=True, name="keeping-library")
                self._loading.start()
            return False
        texts = pieces(prompt)
        if not texts:
            return False
        try:
            keep, plain = self.vectors
            got = np.asarray(self._embed(texts, seconds), dtype="float32")
            return bool(((got @ keep.T).max(axis=1) - (got @ plain.T).max(axis=1) >= MARGIN).any())
        except _FAILED as failed:
            if isinstance(failed, ValueError):  # vectors of another length: the sidecar serves another model now
                self.vectors = None
            self._again = time.monotonic() + _PAUSE
            return False


def main() -> None:
    from . import config as settings
    from . import sidecar

    parser = argparse.ArgumentParser(description="How well the library's lines tell each other apart on the embedding "
                                                 "model in use: each line against all the others.")
    parser.add_argument("--data-dir", type=Path)
    config = settings.load(parser.parse_args().data_dir)
    url, store = sidecar.address(config), sidecar.store_id(config.file(config.values["storage"]["database"]))
    library = Library(
        lambda texts, seconds: sidecar.send(url, store, "/embed", {"texts": texts}, seconds)[1]["vectors"])
    try:
        library.load()
    except _FAILED as failed:
        sys.exit(f"The sidecar of this store did not embed the library ({type(failed).__name__}: {failed}).")
    (keep, plain), (kept, ordinary) = lists(), library.vectors

    def nearest(lines, others, same: bool):  # how close each line is to the closest of the others, itself left out
        close = lines @ others.T
        if same:
            np.fill_diagonal(close, -1.0)
        return close.max(axis=1)

    from .core import _KEEPS  # the word list: a message it knows is reminded for before the library is asked

    as_keep = nearest(kept, kept, True) - nearest(kept, ordinary, False)
    as_plain = nearest(ordinary, kept, False) - nearest(ordinary, ordinary, True)
    worded = np.array([bool(_KEEPS.search(line)) for line in keep])
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"model: {(sidecar.health(url) or {}).get('model')}")
    for margin in sorted({0.0, 0.02, 0.05, 0.08, 0.12, MARGIN}):
        print(f"margin {margin:.2f}{' (in use)' if margin == MARGIN else '':9}  reminds for "
              f"{(as_keep >= margin).sum()} of {len(keep)} to keep ({((as_keep >= margin) | worded).sum()} with the "
              f"word list), and for {(as_plain >= margin).sum()} of {len(plain)} ordinary")
    for title, lines, margins, wrong in (
            ("to keep, reminded for by neither", keep, as_keep, (as_keep < MARGIN) & ~worded),
            ("ordinary, reminded for", plain, as_plain, as_plain >= MARGIN)):
        print(f"\n{title}:")
        for line, margin in sorted(zip(np.array(lines)[wrong], margins[wrong]), key=lambda pair: pair[1]):
            print(f"  {margin:+.3f}  {line}")


if __name__ == "__main__":
    main()
