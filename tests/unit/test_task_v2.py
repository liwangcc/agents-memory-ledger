"""Exercise the frozen data and regression rules without GPU dependencies."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))
import task_gate as gate
import task_recall as data


def record(key, fact, yes, no):
    return dict(id=key, kind="task", family=key, fact=fact, yes=yes, no=no)


def test_pairs_are_atomic_and_cross_negatives_are_not_duplicates():
    a = record("a", "The hall opens at noon", "When can I visit the hall?", "Who owns the hall?")
    b = record("b", "The hall belongs to Sue", a["no"], a["yes"])
    rows, blocked, _ = data.split([a, b, dict(a, id="c")], [])
    assert [r["id"] for r in rows] == ["a", "b"]
    assert rows[0]["group"] == rows[1]["group"] and rows[0]["split"] == rows[1]["split"]
    assert set(blocked) == {"c"}
    assert not data.split([a], ["WHEN CAN I VISIT THE HALL"])[0]
    with pytest.raises(ValueError, match="conflicting"):
        data.split([a, dict(a, id="d", no=a["yes"], yes=a["no"])], [])


def test_cross_language_twins_group_or_drop(monkeypatch):
    a = record("a", "山庄十点开门营业", "我几点能进山庄", "山庄门票售价多少")
    b = record("b", "The lodge opens at ten", "When can I visit?", "Who owns this place?")

    def sim(texts, _):
        for key in ("fact", "yes"):
            yield texts.index(a[key]), texts.index(b[key]), .99

    monkeypatch.setattr(data, "embeddings", sim)
    rows, blocked, _ = data.split([a, b], [], model=True)
    assert len(rows) == 1 and blocked == {"b": "near pair a"}


def test_incomplete_writer_and_duplicate_field():
    with pytest.raises(ValueError, match="incomplete"):
        data.read_writer(b"", "Q")
    with pytest.raises(ValueError, match="duplicate JSON"):
        data.read_writer(b'{"id":"a","id":"b"}', "Q")


def test_review_rejects_stale_inputs_and_conflicting_decisions():
    original = b'{"Q0001":"old issue"}'
    writers = {"Q": "reviewed"}
    review = dict(writers=writers, base_exclusions_sha256=data.sha(original),
                  restore={"Q0001": "fixed"}, exclude={"Q0002": "ambiguous"})
    assert data.reviewed_exclusions(writers, original, review) == review["exclude"]
    for changed, base in [({"Q": "new"}, original), (writers, b"{}")]:
        with pytest.raises(ValueError, match="since review"):
            data.reviewed_exclusions(changed, base, review)
    with pytest.raises(ValueError, match="restoration"):
        data.reviewed_exclusions(writers, original, dict(review, exclude={"Q0001": "conflict"}))


def test_reviewed_rows_match_snapshots_and_exclusions():
    rows, audit = data.sealed(data.REVIEWED)
    drafts = {r["id"]: r for prefix, name in data.WRITERS.items()
              for r in data.read_writer((data.REVIEWED / name).read_bytes(), prefix)}
    assert {r["id"] for r in rows} == drafts.keys() - audit["excluded"].keys()
    assert {"Q0051", "Q0246", "Q0687", "Q0928", "Q0979"} <= audit["excluded"].keys()
    assert "Q0700" not in audit["excluded"]
    for r in rows:
        source = drafts[r["id"]]
        assert all(r[k] == source[k] for k in ("fact", "kind", "family"))
        assert all(r[k] == source[k].rstrip("。?!？！. ") for k in data.LABELS)


def test_generic_relabel_changes_only_second_targets():
    rows, audit = data.sealed(data.REVIEWED)
    original = [{k: v for k, v in r.items() if k != "no_label"} for r in rows]
    assert data.sha(data.lines(original)) == data.PRE_RELABEL_SHA
    assert data.sha(data.lines(rows)) == data.REVIEWED_SHA
    assert audit["generic_relabel"]["no_to_yes"] == {"train": 148, "dev": 20}
    assert audit["generic_relabel"]["targets"] == {
        "train": {"YES": 1784, "NO": 1488}, "dev": {"YES": 190, "NO": 150}}
    assert all(data.target(r, "yes") == 1 for r in rows)
    assert all(r["kind"] == "generic" and r["no_label"] == "YES"
               for r in rows if data.target(r, "no"))
    if data.RELABEL.exists():
        assert data.relabel(original) == rows
        with pytest.raises(ValueError, match="source dataset"):
            data.relabel(rows)


def test_relabel_rejects_rehashed_target_swap(tmp_path):
    rows, audit = data.sealed(data.REVIEWED)
    old, new = [next(r for r in rows if r["kind"] == "generic" and r["split"] == "dev"
                     and data.target(r, "no") == y) for y in (1, 0)]
    new["no_label"] = old.pop("no_label")
    raw = data.lines(rows)
    (tmp_path / "rows.jsonl").write_bytes(raw)
    for name in data.WRITERS.values():
        (tmp_path / name).write_bytes((data.REVIEWED / name).read_bytes())
    (tmp_path / "audit.json").write_text(json.dumps(dict(audit, dataset_sha256=data.sha(raw))))
    with pytest.raises(ValueError, match="generic relabel"):
        data.sealed(tmp_path)


def test_history_ignores_permitted_facts_but_catches_regression():
    rows = [dict(key="q", targets=["a"], ok=["b"], docs=[dict(key=k) for k in "abc"])]
    old = {"q": dict(full=["a"], pointers=[])}
    assert not gate.history_problems(rows, old, {"q": dict(full=["a", "b"], pointers=[])})
    problems = gate.history_problems(rows, old, {"q": dict(full=["c"], pointers=["a"])})
    assert problems[0]["lost"] == ["a"] and problems[0]["noise"] == ["c"]
    with pytest.raises(ValueError):
        gate.history_problems(rows, old, {})


def test_service_rejects_ties_on_blind_and_catches_late_swap():
    fixture = gate.task_fixture([dict(id="a", fact="Alice prefers blue.", applies="Alice?", out_of_scope="Bob?")])
    rows = [dict(qid=q["id"], shown=q["targets"][:], tail=[], pointers=[], ms=1)
            for _ in range(2) for q in fixture["queries"]]
    old = dict(rows=rows, summary=gate.run.summarize(rows, fixture, 2), repeats=2, device="cuda",
               fixture_sha256="fixture", semantic=dict(device="cuda", judge_loaded=True, reminder_loaded=True))
    new = deepcopy(old)
    assert not gate.compare(fixture, [old, new])
    assert len(gate.compare(fixture, [old, new], True)) == 2
    new["rows"][2]["shown"], new["rows"][3]["shown"] = [], ["a"]
    assert len(gate.compare(fixture, [old, new])) == 2
    new["semantic"]["judge_loaded"] = False
    with pytest.raises(ValueError):
        gate.compare(fixture, [old, new])


def test_candidate_requires_verified_weights(tmp_path):
    (tmp_path / "adapter_model.safetensors").write_bytes(b"example")
    meta = dict(status="complete", task="judge", data=dict(task_v2={}), adapter_sha256=data.sha(b"example"))
    (tmp_path / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="dev verification"):
        gate.candidate(tmp_path)
    (tmp_path / "results").mkdir()
    check = dict(passed=True, n=100, max_absolute_difference=.0001)
    (tmp_path / "results/dev-consistency-test.json").write_text(json.dumps(check), encoding="utf-8")
    assert gate.candidate(tmp_path) == meta
    (tmp_path / "adapter_model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="frozen"):
        gate.candidate(tmp_path)
