"""The December source is an addition to the registered B2 material."""

import json
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
import new_fit as fit
import new_isolate as isolate
import new_recall as new
from scenario_keywords import load

SEAL = "93152a3c84cac0baa4a8e6b6e2ff85206c4ecc2ca278b88cad015961bbf6feec"


def test_full_projection_and_only_authorized_changes():
    rows, flips, _ = new.drafts()
    pairs = new.project(rows, flips, [])
    assert len(rows) == 600 and len(pairs) == 1290
    assert Counter(p["y"] for p in pairs) == {1: 699, 0: 591}
    assert len(flips) == 9
    actual = {p["key"].split("/", 1)[1]: (p["q"], p["doc"], p["y"]) for p in pairs}
    for r in rows:
        prefix = r["id"] + "/"
        if r["kind"] == "twohop":
            q = new.judged_recall.two_hop_query(r["yes"], [{"content": r["bridge"]}])
            assert actual.pop(prefix + "bridge") == (r["yes"], r["bridge"], 1)
            assert actual.pop(prefix + "fact") == (q, r["fact"], 1)
            assert actual.pop(prefix + "other") == (q, r["other"], 0)
        else:
            assert actual.pop(prefix + "yes") == (r["yes"], r["fact"], 1)
            assert actual.pop(prefix + "no") == (r["no"], r["fact"], int(prefix + "no" in flips))
    assert not actual


@pytest.mark.parametrize("bad", ["G086/no", "G001/yes", "G999/no", "G116/no", "Q008/no"])
def test_bad_or_duplicate_flip_rejected(tmp_path, bad):
    for name in new.FILES:
        (tmp_path / name).write_bytes((new.HERE / name).read_bytes())
    decision = load(new.HERE / "decisions.json")
    decision["flip_no_to_yes"].append(bad)
    (tmp_path / "decisions.json").write_text(json.dumps(decision), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid flip"):
        new.drafts(tmp_path)


def test_family_not_writer_order_or_label():
    rows, _, _ = new.drafts()
    a, b = rows[0], dict(rows[100], family=rows[0]["family"])
    assert len({p["split"] for p in new.project([a, b], set(), []) + new.project([b, a], {"G001/no"}, [])}) == 1
    assert len(new.project([a, b], set(), [a["id"]])) == 2
    with pytest.raises(ValueError, match="duplicate or conflicting"):
        new.project([dict(a, no=a["yes"])], set(), [])


def test_external_and_cross_group_quarantine(monkeypatch):
    rows, _, _ = new.drafts()
    hop = next(r for r in rows if r["kind"] == "twohop")
    a, b = rows[0], dict(rows[1], fact=rows[0]["fact"])

    def semantic(texts, start, model, metadata):
        metadata["vectors_sha256"] = "test"
        yield texts.index(hop["other"]), 0, "cosine", 0.94

    monkeypatch.setattr(isolate.old, "semantic", semantic)
    report = isolate.isolate([a, b, hop], {}, {new.second(hop): [(0, 1)]}, {}, None)
    assert set(report["quarantine"]) == {a["id"], b["id"], hop["id"]}
    assert {h["left"][1] for h in report["findings"]} >= {"second", "fact", "other"}
    assert hop["other"] not in json.dumps(report, ensure_ascii=False)


def test_registered_seal_and_partition(tmp_path):
    pairs, info = fit.sealed(new.SEALED, SEAL)
    registration = load(fit.REGISTER)
    assert registration["manifest_sha256"] == SEAL
    assert registration["pairs_sha256"] == info["pairs_sha256"]
    assert registration["isolation_sha256"] == info["isolation_sha256"]
    assert registration["encoded_rows_sha256"] == info["data"]["encoded_rows_sha256"]
    assert registration["added_encoded_rows_sha256"] == info["data"]["added"]["encoded_rows_sha256"]
    report = load(new.SEALED / "isolation.json")
    families = {}
    for p in pairs:
        assert families.setdefault(p["family"], p["split"]) == p["split"]
    assert report["compared"] == 1980
    assert report["protected_unique"] == 65811
    assert not report["findings"] and not report["quarantine"]
    assert Counter(p["split"] for p in pairs) == {"train": 1169, "dev": 121}
    assert Counter(families.values()) == {"train": 543, "dev": 57}
    assert {
        "R-A1",
        "R-A2",
        "T-A1",
        "T-A2",
        "LoCoMo",
        "LongMemEval-S/102",
        "PMB/retrieval",
        "training/recall/scenario-v1/b2/sealed/rows.jsonl",
    } <= report["sources"].keys()
    assert set(report["quarantine"]).isdisjoint(p["key"].split("/")[1] for p in pairs)
    assert info["data"]["b2_lock_sha256"] == new.PRIOR_SHA
    for split, count in new.prior()["inputs"]["counts"].items():
        assert info["data"]["counts"][split] == count + sum(p["split"] == split for p in pairs)
    for name in ("manifest.json", "pairs.jsonl", "isolation.json"):
        (tmp_path / name).write_bytes((new.SEALED / name).read_bytes())
    with (tmp_path / "pairs.jsonl").open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="SHA mismatch"):
        fit.sealed(tmp_path, SEAL)


def test_protocol_matches_cross_groups_only_once():
    texts = ["quartz 174", "quartz 810", "quartz 810"]
    matches = {(i, j, method) for i, j, method, _ in isolate.protocol_matches(texts, 1)}
    assert matches == {(2, 1, "chars5"), (2, 1, "letters3"), (2, 0, "letters3"), (1, 0, "letters3")}


def test_inconsistent_isolation_is_rejected():
    report = load(new.SEALED / "isolation.json")
    with pytest.raises(ValueError, match="quarantine"):
        fit.projection(dict(report, quarantine=["G001"]))
    with pytest.raises(ValueError, match="incomplete"):
        fit.projection(dict(report, inputs={}))
    with pytest.raises(ValueError, match="script changed"):
        fit.projection(dict(report, scripts=dict(report["scripts"], **{"new_isolate.py": "stale"})))
