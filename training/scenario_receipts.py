"""Validate cross-review receipts without opening author labels or private token maps."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from scenario_data import LABELS, plain, read_lines
from scenario_keywords import put, require, save
from task_recall import lines, norm, sha
from v4_data import file_sha


def read_packet(path, digest):
    tokens = []
    for record in read_lines(path, digest):
        require(set(record) == {"pair_token", "query", "document"}, "unexpected packet fields")
        tokens.append(record["pair_token"])
    require(tokens and len(tokens) == len(set(tokens)), "empty packet or duplicate token")
    return tokens


def inspect(tokens, sources):
    """Verify order and exact coverage of one or more consecutive, hand-reviewed shards."""
    records = []
    for path, digest in sources:
        for r in read_lines(path, digest):
            i = len(records)
            require(set(r) == {"pair_token", "label", "reason"} and
                    i < len(tokens) and tokens[i] == r["pair_token"], f"receipt token/fields at {i+1}")
            require(r["label"] in LABELS and plain(r["reason"]) and len(r["reason"]) <= 280 and
                    norm(r["reason"]) not in {"相关", "无关", "主题相近", "yes", "no"},
                    f"invalid judgment at {i+1}")
            records.append(r)
    require(len(records) == len(tokens), "incomplete receipt")
    return records


def freeze(packet, digest, sources, reviewer, manifest, aggregate=None):
    records = inspect(read_packet(packet, digest), sources)
    require(len(sources) == 1 or aggregate, "need an output for multiple parts")
    require(not manifest.exists() and (not aggregate or not aggregate.exists()), "already frozen")
    if aggregate:
        raw = lines(records)
        put(aggregate, raw)
        require(file_sha(aggregate) == sha(raw), "changed aggregate")
    target = aggregate or sources[0][0]
    receipt = dict(packet_sha256=digest, reviewer=reviewer, count=len(records),
                   sha256=file_sha(target), parts=[d for _, d in sources],
                   label_counts=dict(Counter(x["label"] for x in records)),
                   unique_reasons=len({norm(x["reason"]) for x in records}),
                   checker_sha256=file_sha(Path(__file__)), generation_seed=None,
                   scope="receipt integrity only")
    save(manifest, receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", nargs=2, required=True)
    parser.add_argument("--receipt", nargs=2, action="append", required=True)
    parser.add_argument("--reviewer", choices=("gpt", "gemini"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--aggregate", type=Path)
    args = parser.parse_args()
    print(freeze(Path(args.packet[0]), args.packet[1], [(Path(f), d) for f, d in args.receipt],
                 args.reviewer, args.manifest, args.aggregate))
