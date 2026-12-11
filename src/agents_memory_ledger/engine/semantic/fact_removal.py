"""Preview the exact rows a permanent deletion will erase and check them again under the write lock."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

MAX_BATCH = 100
SINGLE_ACTIONS = frozenset({"forget", "remove"})
BATCH_ACTION = "forget_many"
APPROVED_SNAPSHOT = "_approved_snapshot"


def fact_id(orig, value) -> int | None:
    if not orig._is_fact_id(value) or isinstance(value, bool):
        return None
    if isinstance(value, float) and abs(value) >= 2**53:
        return None
    try:
        number = int(value)
    except (ValueError, OverflowError):
        return None
    return number if -(2 ** 63) <= number < 2 ** 63 else None


def batch_ids(orig, values) -> tuple[int, ...]:
    if not isinstance(values, list) or not 2 <= len(values) <= MAX_BATCH:
        return ()
    ids = [fact_id(orig, value) for value in values]
    if any(value is None or value <= 0 for value in ids):
        return ()
    unique = tuple(sorted(set(ids)))
    return unique if len(unique) == len(ids) else ()


def placeholders(values) -> str:
    return ",".join("?" for _ in values)


def id_labels(ids) -> str:
    return ", ".join(f"#{number}" for number in ids)


@dataclass(frozen=True)
class Removal:
    selected: tuple[int, ...]
    included: tuple[int, ...]
    missing: tuple[int, ...]
    labels: tuple[tuple[int, str], ...]  # (fact id, its text) of each fact it erases, the merged ones included
    digest: str

    @property
    def merged(self) -> tuple[int, ...]:
        return tuple(sorted(set(self.included) - set(self.selected)))

    def texts(self, ids) -> list[tuple[int, str]]:
        """(fact id, text) of *ids*, in that order."""
        known = dict(self.labels)
        return [(i, known.get(i, "")) for i in ids]


def preview(read, ids: tuple[int, ...], database: str) -> Removal:
    tables = {r[0] for r in read(
        "SELECT name FROM sqlite_master WHERE name IN ('fact_merges', 'fact_versions')"
    )}
    marks = placeholders(ids)
    links = []
    if "fact_merges" in tables:
        links = [tuple(r) for r in read(
            f"SELECT from_fact_id, into_fact_id FROM fact_merges WHERE into_fact_id IN ({marks}) "
            "ORDER BY from_fact_id", ids
        )]
    included = tuple(sorted({*ids, *(row[0] for row in links)}))
    current = []
    versions = []
    for start in range(0, len(included), MAX_BATCH):
        group = included[start:start + MAX_BATCH]
        marks = placeholders(group)
        current.extend(tuple(r) for r in read(
            f"SELECT fact_id, content, tags FROM facts WHERE fact_id IN ({marks}) ORDER BY fact_id", group
        ))
        if "fact_versions" in tables:
            versions.extend(tuple(r) for r in read(
                f"SELECT fact_id, version_id, content, tags, status FROM fact_versions "
                f"WHERE fact_id IN ({marks}) ORDER BY fact_id, version_id", group
            ))
    labels = {r[0]: r[2] for r in versions}
    labels.update((r[0], r[1]) for r in current)
    missing = tuple(i for i in ids if i not in labels)
    raw = json.dumps([database, ids, links, current, versions], ensure_ascii=True, separators=(",", ":"))
    return Removal(ids, included, missing, tuple((i, labels[i]) for i in included if i in labels),
                   hashlib.sha256(raw.encode("ascii")).hexdigest())
