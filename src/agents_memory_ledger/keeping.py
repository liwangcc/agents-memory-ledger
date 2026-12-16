"""Whether a message reads like one that states something to keep, told by meaning: each of its sentences is compared,
through the store's own embedding model (the sidecar), with a library of such messages and of ordinary ones
(keeping.txt), and it does when one sentence is closer to the first kind. It only says when the model at work is
reminded to save (core._CUE); what is saved, and whether, stays that model's to decide. Until the sidecar has embedded
the library nothing reads so, and the word list (core._KEEPS) is all there is.

    python -m agents_memory_ledger.keeping [--data-dir DIR]    how well the library's lines tell each other apart on
                                                               the embedding model in use (its sidecar must be up)
    python -m agents_memory_ledger.keeping --check FILE        what messages the library has never seen are taken for:
                                                               FILE as keeping.txt, a blank line between messages"""
from __future__ import annotations

import argparse
import http.client
import re
import sys
import threading
import time
from pathlib import Path

from . import user_input

try:
    import numpy as np
except ImportError:  # the engine runs without it too: then only the word list reminds
    np = None

FILE = Path(__file__).with_name("keeping.txt")
# How much closer to a line to keep than to an ordinary one a sentence must be. Measured 2026-12-07 on bge-m3 with the
# two commands above, the word list and the library together, at 0.00 / 0.02 / 0.05. The library's lines, each against
# the others: reminded for 69 / 61 / 54 of 73 to keep and 6 / 2 / 1 of 68 ordinary. The messages another model wrote
# (benchmarks/keeping-holdout.txt; the library was changed by what they showed, so they flatter it): for 22 / 19 / 12
# of 23 to keep and 2 / 1 / 0 of 23 ordinary. 0.02, not 0: most messages are ordinary, so the reminders for nothing
# count for more than these shares show, and what 0 adds lies within the noise (in one of those messages a question
# read more like a line to keep than the fact stated beside it). Not 0.05: it loses 7 of the 19. What it is worth on
# messages nobody had looked at, that model's second batch (benchmarks/keeping-holdout-2026-12-07.txt), the same day:
# for 18 / 13 / 6 of 24 to keep and 6 / 3 / 2 of 24 ordinary, 2 of these by words in text pasted with the message,
# which the word list has not read since (written).
# shortcut: one margin for every embedding model, measured on bge-m3; run the command on another and set it by that
MARGIN = 0.02
# where a sentence ends; its closing mark stays with it: a question mark is much of what makes a question one
_SPLIT = re.compile(r"(?<=[。！？!?；;])|\n+|(?<=\.)\s+")
# Pasted with the message, not what the person says: a fenced block; a line that is indented (a frame of a stack
# trace, code) or begins with a date or a time (a log)
_FENCED = re.compile(r"```.*?(?:```|\Z)", re.S)
_PASTED = re.compile(r"(?m)^(?:[ \t]+|\[?(?:\d{4}-\d{2}-\d{2}|\d{1,2}:\d{2})).*$")
# written without spaces (kana, Han, hangul): a character counts as a word
_CJK = re.compile("[%c-%c%c-%c%c-%c]" % (0x3040, 0x30FF, 0x3400, 0x9FFF, 0xAC00, 0xD7AF))
_WORD = re.compile(r"[^\W\d_]+")
_FEWEST = 4  # words: a shorter piece (a fragment of a log, "ok then") says too little to be told apart
_LONGEST = 200  # characters: a longer sentence is cut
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


def messages(text: str) -> tuple[list[str], list[str]]:
    """As lists(), of a file whose messages may run over lines (--check): a blank line ends one."""
    found: dict = {"[keep]": [], "[plain]": []}
    into, lines = None, []
    for line in [*text.splitlines(), ""]:
        if line.strip() in found or not line.strip():
            if lines and into is not None:
                into.append("\n".join(lines))
            into, lines = found.get(line.strip(), into), []
        elif lines or not line.startswith("#"):  # a line of a pasted log may begin with #: a note stands alone
            lines.append(line.rstrip())
    return found["[keep]"], found["[plain]"]


def written(prompt: str) -> str:
    """What the person wrote: *prompt* without what was pasted with it (a fenced block, indented or time-stamped
    lines). The word list (core._KEEPS) reads this too: a pasted note that says "from now on" is not the person
    saying so. shortcut: pasted lines that look like neither stay."""
    return _PASTED.sub("", _FENCED.sub("\n", prompt.strip()))


def pieces(prompt: str) -> list[str]:
    """The sentences of a message that are compared: what the person wrote (written), without pieces of fewer than
    a few words. shortcut: of more than twelve sentences only those at the two ends."""
    found = [user_input.ends(piece.strip(), _LONGEST, "…") for piece in _SPLIT.split(written(prompt))]
    found = [piece for piece in found
             if len(_CJK.findall(piece)) + len(_WORD.findall(_CJK.sub(" ", piece))) >= _FEWEST]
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

    def margins(self, texts: list[str], seconds: float):
        """How much closer each of *texts* is to a line to keep than to any ordinary one; raises what the request
        raises."""
        keep, plain = self.vectors
        got = np.asarray(self._embed(texts, seconds), dtype="float32")
        return (got @ keep.T).max(axis=1) - (got @ plain.T).max(axis=1)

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
            return bool((self.margins(texts, seconds) >= MARGIN).any())
        except _FAILED as failed:
            if isinstance(failed, ValueError):  # vectors of another length: the sidecar serves another model now
                self.vectors = None
            self._again = time.monotonic() + _PAUSE
            return False


def main() -> None:
    from . import config as settings
    from . import sidecar

    parser = argparse.ArgumentParser(description="How well the library tells what states something to keep from what "
                                                 "does not, on the embedding model in use.")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--check", type=Path, metavar="FILE",
                        help="messages the library has never seen, under [keep] and [plain] with a blank line between "
                             "them; without it, the library's own lines, each against all the others")
    options = parser.parse_args()
    config = settings.load(options.data_dir)
    url, store = sidecar.address(config), sidecar.store_id(config.file(config.values["storage"]["database"]))
    library = Library(
        lambda texts, seconds: sidecar.send(url, store, "/embed", {"texts": texts}, seconds)[1]["vectors"])
    try:
        library.load()
        if options.check:
            keep, plain = messages(options.check.read_text(encoding="utf-8"))
            read = [_read(library, message) for message in keep + plain]
            closest, said = np.array([margin for margin, _ in read]), [sentence for _, sentence in read]
            as_keep, as_plain = closest[:len(keep)], closest[len(keep):]
        else:  # a line's closeness to the closest of the others, itself left out
            (keep, plain), (kept, ordinary) = lists(), library.vectors
            among = [lines @ lines.T - 2 * np.eye(len(lines), dtype="float32") for lines in (kept, ordinary)]
            as_keep = among[0].max(axis=1) - (kept @ ordinary.T).max(axis=1)
            as_plain = (ordinary @ kept.T).max(axis=1) - among[1].max(axis=1)
            said = [""] * len(keep + plain)
    except _FAILED as failed:
        sys.exit(f"The sidecar of this store did not embed the text ({type(failed).__name__}: {failed}).")

    from .core import _KEEPS  # the word list: a message it knows is reminded for before the library is asked

    worded = [np.array([bool(_KEEPS.search(written(line))) for line in lines]) for lines in (keep, plain)]
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"model: {(sidecar.health(url) or {}).get('model')}")
    for margin in sorted({0.0, 0.02, 0.05, 0.08, 0.12, MARGIN}):
        print(f"margin {margin:.2f}{' (in use)' if margin == MARGIN else '':9}  reminds for "
              f"{(as_keep >= margin).sum()} of {len(keep)} to keep ({((as_keep >= margin) | worded[0]).sum()} with "
              f"the word list), and for {(as_plain >= margin).sum()} of {len(plain)} ordinary "
              f"({((as_plain >= margin) | worded[1]).sum()} with the word list)")
    for title, lines, margins, words, wrong, told in (
            ("to keep, reminded for by neither", keep, as_keep, worded[0], (as_keep < MARGIN) & ~worded[0], said),
            ("ordinary, reminded for", plain, as_plain, worded[1], (as_plain >= MARGIN) | worded[1], said[len(keep):])):
        print(f"\n{title}:")
        for n in sorted(np.flatnonzero(wrong), key=lambda n: margins[n]):
            first = lines[n].splitlines()[0]
            by = "the word list" if words[n] and margins[n] < MARGIN else told[n] if told[n] != first else ""
            print(f"  {margins[n]:+.3f}  {first[:100]}" + (f"   <- {by[:80]}" if by else ""))


def _read(library: Library, message: str) -> tuple[float, str]:
    """(the margin of the sentence of *message* that reads most like one to keep, that sentence); -1 with nothing to
    compare."""
    texts = pieces(message)
    if not texts:
        return -1.0, ""
    margins = library.margins(texts, _LOAD_SECONDS)
    return float(margins.max()), texts[int(margins.argmax())]


if __name__ == "__main__":
    main()
