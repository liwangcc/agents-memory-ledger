"""Whether a new fact says what a stored one says in other words, told by meaning. When a fact is added, the store's
own embedding model (the sidecar) says which current facts are closest to it, and those at COS or closer are listed in
the answer with the ones whose words overlap (the engine's write_check): the model that added the fact decides whether
one changed into the other, both say the same, or both hold. Nothing is refused or merged here, and only an add asks:
a change to a fact that is there is not looked at. Where no sidecar embeds, the words alone tell.

    python -m agents_memory_ledger.alike [--data-dir DIR]    how a cosine tells pairs of facts that say the same from
                                                             pairs that do not (alike.txt), on the embedding model in
                                                             use (its sidecar must be up)"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

FILE = Path(__file__).with_name("alike.txt")
# The cosine from which a current fact is shown with a new one. Measured 2026-12-08 with the command above on bge-m3:
# at 0.70 / 0.75 / 0.80 / 0.85 it shows 25 / 23 / 21 / 16 of the 26 pairs that say the same and 9 / 3 / 1 / 0 of the
# 26 that do not. 0.75: below it, facts that say other things of one subject come in fast; the three it lets in are
# each of one shape with their pair, on another subject ("Ana owns billing" / "Ana owns onboarding"): a line for the
# model to read. Not 0.80: the sidecar embeds a stored fact with its tags (keywords), the pairs of alike.txt are bare
# sentences, so a stored fact reads a little farther from a new one than its pair here does. What 0.75 leaves out
# are a loose paraphrase (0.70) and two pairs in two languages (0.73, 0.75).
# shortcut: one bar for every embedding model, measured on bge-m3; run the command on another and set it by that
COS = 0.75
SHOWN = 3  # facts listed at most, the closest first
_CHANGED = ("If one of these changed into the new fact, run forget {{fact_id: {new}}} and change {{fact_id: <old id>, "
            "content}} instead (one history); if both hold, keep both.")
_SAME = (" If one says the same as the new fact, merge {{fact_id: <old id>, from: [{new}]}}: one fact, both histories "
         "kept.")


def listed(provider, answer: str, content: str) -> str:
    """The engine's *answer* to an add of *content*, with the current facts that read like it under "similar"
    (fact_id, content, similarity), after those its words found, and the engine's own word on what to do with them.
    The answer as it was when nothing was added or the sidecar gave no use: the fact is stored either way."""
    result = json.loads(answer)
    if result.get("status") != "added":
        return answer
    new = result["fact_id"]
    known = {new, *(entry["fact_id"] for key in ("similar", "possible_conflicts") for entry in result.get(key, ()))}
    try:  # the sidecar brings its index up to the store first: the new fact is among its answers, and left out here
        found = provider.sidecar("/candidates", {"query": content, "tau": COS, "limit": SHOWN + len(known),
                                                  "min_trust": 0.0}, provider.sidecar_timeout).get("candidates", [])
        close = {int(one["fact_id"]): float(one["cos"]) for one in found
                 if int(one["fact_id"]) not in known and float(one["cos"]) >= COS}
        rows = provider.store.read(f"SELECT fact_id, content FROM facts WHERE fact_id IN "
                                    f"({','.join('?' * len(close))})", list(close)) if close else []
    except Exception as failed:  # noqa: BLE001 - neither the sidecar nor its answer may fail an add that is done
        provider.sidecar_failed(failed)
        return answer
    alike = sorted(({"fact_id": row["fact_id"], "content": row["content"],
                     "similarity": round(close[row["fact_id"]], 2)} for row in rows),
                   key=lambda entry: -entry["similarity"])[:SHOWN]
    if not alike:
        return answer
    result["similar"] = [*result.get("similar", []), *alike]
    if "forgotten_before" not in result:  # there the hint is about what the user had asked to forget
        hint = result.get("hint") or _CHANGED.format(new=new)
        result["hint"] = hint if "merge {" in hint else hint + _SAME.format(new=new)
    return json.dumps(result, ensure_ascii=False)


def pairs(text: str | None = None) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """(the pairs of facts that say the same, those that do not) of alike.txt, or of *text*: a pair is a line, its
    two facts apart by " | "."""
    found: dict = {"[same]": [], "[other]": []}
    into = None
    for line in (FILE.read_text(encoding="utf-8") if text is None else text).splitlines():
        line = line.strip()
        if line in found:
            into = found[line]
        elif line and not line.startswith("#") and into is not None:
            one, _, other = line.partition(" | ")
            into.append((one.strip(), other.strip()))
    return found["[same]"], found["[other]"]


def main() -> None:
    import numpy as np

    from . import config as settings
    from . import keeping, sidecar

    parser = argparse.ArgumentParser(description="How well a cosine tells facts that say the same from facts that do "
                                                 "not, on the embedding model in use.")
    parser.add_argument("--data-dir", type=Path)
    config = settings.load(parser.parse_args().data_dir)
    url, store = sidecar.address(config), sidecar.store_id(config.file(config.values["storage"]["database"]))
    same, other = pairs()
    texts = [text for pair in same + other for text in pair]
    try:
        vectors = np.asarray([vector for start in range(0, len(texts), keeping._BATCH) for vector in sidecar.send(
            url, store, "/embed", {"texts": texts[start:start + keeping._BATCH]},
            keeping._LOAD_SECONDS)[1]["vectors"]], dtype="float32")
        cosines = (vectors[0::2] * vectors[1::2]).sum(axis=1)
    except keeping._FAILED as failed:
        sys.exit(f"The sidecar of this store did not embed the text ({type(failed).__name__}: {failed}).")
    as_same, as_other = cosines[:len(same)], cosines[len(same):]
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"model: {(sidecar.health(url) or {}).get('model')}")
    for bar in sorted({0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, COS}):
        print(f"cosine {bar:.2f}{' (in use)' if bar == COS else '':9}  shows {(as_same >= bar).sum()} of {len(same)} "
              f"pairs that say the same, and {(as_other >= bar).sum()} of {len(other)} that do not")
    for title, lines, values, order in (
            ("say the same, the farthest first", same, as_same, np.argsort(as_same, kind="stable")),
            ("do not, the closest first", other, as_other, np.argsort(-as_other, kind="stable"))):
        print(f"\n{title}:")
        for n in order:
            print(f"  {values[n]:.3f}  {lines[n][0]}  |  {lines[n][1]}")


if __name__ == "__main__":
    main()
