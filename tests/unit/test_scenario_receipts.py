"""Exercise only frozen past cross-review returns and unlabelled packet metadata."""
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
import scenario_receipts as receipts
import scenario_revision as revision
from scenario_keywords import SPEC, load, put
from task_recall import sha


def test_shards_bind_to_packet(tmp_path):
    state = load(SPEC / "review-01/private/state.json")
    folder = SPEC / "review-01/gpt"
    packet_sha = load(SPEC / "review-01/private/audit.json")["packets"]["gpt"]["packet_sha256"]
    rows = revision.pair(state["reviews"]["gpt"])[0].read_bytes().splitlines(keepends=True)
    parts = []
    for i in range(3):
        f = tmp_path / f"{i}.jsonl"
        raw = b"".join(rows[i*500:(i+1)*500])
        put(f, raw)
        parts.append((f, sha(raw)))
    args = folder / "packet.jsonl", packet_sha
    manifest, aggregate = tmp_path / "receipt.json", tmp_path / "all.jsonl"
    with pytest.raises(ValueError, match="token"):
        receipts.freeze(*args, parts[::-1], "gpt", manifest, aggregate)
    with pytest.raises(ValueError, match="incomplete"):
        receipts.freeze(*args, parts[:-1], "gpt", manifest, aggregate)
    assert not manifest.exists() and not aggregate.exists()
    meta = receipts.freeze(*args, parts, "gpt", manifest, aggregate)
    assert meta["count"] == 1500 and meta["sha256"] == state["reviews"]["gpt"][1]
    assert meta["label_counts"]["UNCERTAIN"] == 34
    with pytest.raises(ValueError, match="already frozen"):
        receipts.freeze(*args, parts, "gpt", manifest, aggregate)


def test_verify_single_without_reformatting(tmp_path):
    state = load(SPEC / "review-01/private/state.json")
    folder = SPEC / "review-01/gemini"
    packet_sha = load(SPEC / "review-01/private/audit.json")["packets"]["gemini"]["packet_sha256"]
    expected = state["reviews"]["gemini"]
    result = receipts.freeze(folder / "packet.jsonl", packet_sha, [revision.pair(expected)],
                             "gemini", tmp_path / "proof.json")
    assert result["count"] == 1500 and result["sha256"] == expected[1]
    assert result["label_counts"] == {"YES": 504, "NO": 996}


def test_new_packets_cover_only_whole_replacements():
    plan = revision.verified(SPEC / "review-02/private/revision.json",
                             "84880edfd18425f1bb8c80b389ac23f406955e85ceaa5b535320cc34a4582e38")
    prior = revision.verified(*revision.pair(plan["previous"]))
    for reviewer, info in plan["delta"].items():
        packet = revision.read(info["packet"])
        mapping = revision.verified(*revision.pair(info["mapping"]))
        old = load(SPEC / ("review-01/private/" + reviewer + "-map.json"))
        assert not mapping.keys() & old.keys()
        author = revision.other(reviewer)
        rows = revision.read(plan["replacements"][author])
        docs = {k: (q, doc) for k, q, doc, _ in revision.sd.matrix(rows)}
        assert len(docs) == info["count"] == len(packet)
        for row in packet:
            k = tuple(mapping.pop(row["pair_token"]))
            assert k[0] in prior["conflict_scenarios"]
            assert docs.pop(k) == (row["query"], row["document"])
        assert not docs and not mapping
    assert len(prior["retained"]) == 135
