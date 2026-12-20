"""Scenario regression checks. No private blind cases or real stores."""
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "training"), str(ROOT / "benchmarks")]
import scenario_data as data
import scenario_gate as gate
import scenario_keywords as kw
import scenario_select as selection
from task_recall import lines, sha


def receipt(full="", pointers=""):
    return dict(full=list(full), pointers=list(pointers))


def compare(a, b, targets="ab", ok=""):
    return gate.compare(dict(key="row", ids=list("abcdefgh"), targets=list(targets), ok=list(ok)), a, b)


def test_added_target_and_permutation():
    r = compare(receipt("a"), receipt("ba"))
    assert r["gained_at5"] == ["b"] and not r["lost_at5"]
    assert r["rank_changes"][0]["target_ahead"] == ["b"]
    r = compare(receipt("ab"), receipt("ba"))
    assert not r["lost_full"] and not r["lost_at5"] and not r["gained_at5"]
    assert gate.totals([r])["delta"]["M"] == 0


def test_tail_and_pointer_destinations():
    r = compare(receipt("ab"), receipt("cdefga", "b"), ok="c")
    assert r["to_tail"] == ["a"] and r["to_pointer"] == ["b"]
    assert r["lost_at5"] == ["a", "b"] and r["lost_full"] == ["b"]
    assert r["metrics"][1]["W"] == 4 and not r["metrics"][1]["H"]
    r = compare(receipt("a", "b"), receipt("b"))
    assert r["disappeared"] == ["a"] and r["pointer_to_full"] == ["b"]
    assert not r["pointer_disappeared"]


def test_empty_pointer_and_allowed():
    r = compare(receipt(), receipt("c", "d"), "", ok="c")
    m = r["metrics"][1]
    assert (m["Z"], m["Zany"], m["E"], m["W"]) == (0, 1, 1, 0)
    assert r["extra_pointers"] == ["d"] and not r["noise_added"]
    with pytest.raises(ValueError):
        compare(receipt("a"), receipt("a", "a"))
    with pytest.raises(ValueError):
        compare(receipt(), receipt("z"))
    with pytest.raises(ValueError):
        compare(receipt(), receipt("a"), ok="a")


def test_budget_and_ties():
    rows = [dict(epoch=i, old_loss=selection.POLICY["old_loss_max"], jdev=dict(H=119, E=216, W=25, M=14),
                 contrast=dict(correct=55, false_positive=6)) for i in range(1, 4)]
    assert selection.choose(rows, 6) == 1
    rows[1]["jdev"]["H"] += 1
    assert selection.choose(rows, 6) == 2
    rows[1]["jdev"]["W"] += 1
    rows[0]["old_loss"] += 1e-6
    rows[2]["contrast"]["false_positive"] += 1
    assert selection.choose(rows, 6) is None
    with pytest.raises(ValueError):
        selection.choose(rows[:2], 6)
    with pytest.raises(ValueError):
        selection.loss_old([], {})
    with pytest.raises(ValueError):
        selection.j_metrics([], {})


def test_contrast_uses_targets_and_keeps_c68_ids():
    rows, _ = selection.v2.sealed(selection.v2.REVIEWED)
    scores = {f"task-v2/{r['id']}/{k}": 1 if selection.v2.target(r, k) else -1
              for r in rows if r["split"] == "dev" for k in selection.v2.LABELS}
    ref = selection.contrast(rows, scores)
    assert ref["correct"] == 68 and ref["false_positive"] == 0
    assert ref["pair_ids_sha256"] == kw.load(selection.LOCK)["c68"]["pair_ids_sha256"]
    # A second positive sharing a query with a first positive creates no extra contrast.
    extra = [dict(id="a", split="dev", group="a", yes="shared", no="other"),
             dict(id="b", split="dev", group="a", yes="another", no="shared", no_label="YES")]
    assert selection.contrast(rows + extra, scores) == ref


def test_sealed_keyword_training_and_fixture_sources():
    from jsonschema import Draft202012Validator
    from task_recall import sealed, REVIEWED
    from scenario_train import LOCK
    lock = kw.load(LOCK)
    schema = Draft202012Validator(kw.load(kw.SPEC / "keywords.schema.json"))
    rows, _ = sealed(REVIEWED)
    entries = kw.sealed(rows, kw.B1 / "v2-keywords.jsonl", lock["inputs"]["keyword_sha256"])
    assert len(entries) == 1806
    for e in entries.values():
        schema.validate(e)
    assert selection.local_hashes() == selection.current_files(lock["local_files"])
    with pytest.raises(ValueError, match="unknown profile replay origin"):
        selection.current_files({**lock["local_files"], "training/scenario_select.py": "unknown"})
    assert selection.trainer_hashes() == lock["trainer_files"]
    fixture = gate.task_fixture()
    assert len(fixture["facts"]) == 12 and len(fixture["queries"]) == 24
    assert all(f["title"] != f["id"] and 3 <= len(f["keywords"]) <= 6 for f in fixture["facts"])
    with pytest.raises(ValueError):
        kw.inventory(rows, [next(iter(entries.values()))]*2)
    with pytest.raises(ValueError):
        kw.check_words("abc", ["ABC", "d", "e"])


def test_verdict_requires_all_rounds_and_independence():
    s = dict(live=dict(multi=16), delta=dict(M=0, U=0))
    h = dict(problems=[], main=s, jt_without_t12=s)
    v = dict(problems=[], rounds=[s]*3)
    ok = dict(problems=[])
    assert gate.verdict(h, v, controls=ok)["status"] == "INCOMPLETE"
    assert gate.verdict(h, v, v, ok)["status"] == "FAIL"
    h["main"] = dict(live=s["live"], delta=dict(M=3))
    assert gate.verdict(h, v, v, ok)["status"] == "PASS"
    assert gate.verdict(h, v, dict(v, problems=["blind-3/Z"]), ok)["status"] == "FAIL"
    assert gate.verdict(h, dict(v, problems=["service-2/W"]), v, ok)["status"] == "FAIL"
    with pytest.raises(ValueError):
        gate.verdict(h, dict(v, rounds=[s]), v, ok)


def test_runs_and_group_order():
    old = [[[-1], [-2], [-3]]] * 3
    idx = {"s1": {"q1": list(range(15))}, "s2": {"q2": list(range(15, 45))},
           "s3": {"q3": list(range(45, 63))}}
    batches = list(data.schedules(old, idx))
    assert batches == list(data.schedules(old, idx))
    for epoch, size in batches:
        assert [b for b in epoch if min(b) < 0] == old[0]
        assert sorted(i for b in epoch for i in b if i >= 0) == list(range(63))
        assert 30 <= size <= 63
        for group in idx.values():
            cells = next(iter(group.values()))
            places = [i for i, batch in enumerate(epoch) if set(cells) & set(batch)]
            assert places == list(range(min(places), max(places)+1)) and len(places) <= 3


def test_file_integrity(tmp_path):
    f = tmp_path / "part"
    for raw in (b'{"x":1,"x":2}\n', b'{"a":1}\r\n', b'\xef\xbb\xbf{}\n', b'{}\n\n'):
        f.write_bytes(raw)
        with pytest.raises(ValueError):
            list(data.read_lines(f, sha(raw)))
    f.write_bytes(lines([{"a": 1}]))
    with pytest.raises(ValueError):
        list(data.read_lines(f, "0"*64))


def test_split_ignores_labels_reasons_ids_and_order():
    row = dict(facts=[dict(title="X", content="a", keywords=["b", "c"])],
               queries=[dict(text="d"), dict(text="e")])
    assert data.split_key(row) == data.split_key(dict(row, scenario_id="x", queries=row["queries"][::-1], pairs=[]))
    rows = [dict(row, queries=[dict(text=str(i))], scenario_id=f"g-{i:03}") for i in range(1, 101)]
    plan = data.partition(rows)
    assert plan == data.partition(rows[::-1])
    assert sum(v["split"] == "dev" for v in plan.values()) == 10


def test_matrix_coverage_and_uncertain():
    from copy import deepcopy
    f = data.SPEC / "drafts/gpt/gpt.jsonl"
    if not f.exists():
        pytest.skip("author draft is not packaged")
    scene = next(data.read_lines(f, data.file_sha(f)))
    assert data.validate([scene], "sealed", "gpt")["scenarios"] == 1
    for operation in ("missing", "duplicate", "unknown", "no_reason", "uncertain", "wrong_author"):
        row = deepcopy(scene)
        if operation == "missing":
            row["pairs"].pop()
        if operation == "duplicate":
            row["pairs"][0] = dict(row["pairs"][1], label="NO")
        if operation == "unknown":
            row["pairs"][0]["fact_id"] = "f5" if len(row["facts"]) < 5 else "f0"
        if operation == "no_reason":
            row["pairs"][0]["reason"] = ""
        if operation == "uncertain":
            row["pairs"][0]["label"] = "UNCERTAIN"
            assert data.validate([row])["rewrite"] == 1
        if operation == "wrong_author":
            row["scenario_id"] = "m-002"
        with pytest.raises(ValueError):
            data.validate([row], "sealed", "gpt")
    with pytest.raises(ValueError):
        data.validate([scene], "blind", "gpt")
    with pytest.raises(ValueError):
        data.validate([scene], "blind")
    with pytest.raises(ValueError):
        data.blind_review({"gpt": (f, data.file_sha(f))}, f.parent)


def test_lexical_masks_digits_and_reports_all_neighbors():
    from scenario_isolate import lexical
    result = list(lexical(["abc12xy", "abc23xy", "abc12xy"], 2))
    assert {(i, j, k) for i, j, k, value in result} == {(2, 0, "exact"), (2, 1, "jaccard")}


def test_b2_same_noise_independent_budgets():
    import scenario_b2 as b2
    s = dict(rows=86, positive=60, multi=25, M=17, W=4, H=53, E=68)
    j = dict(rows=258, positive=135, multi=21, M=13, W=24, H=115, E=212)
    rows = [dict(epoch=i, old_loss=.021, jdev=j.copy(), sdev=s.copy()) for i in (1, 2, 3)]
    assert b2.choose(rows, s) == 1
    rows[1]["sdev"]["M"] += 1
    assert b2.choose(rows, s) == 2
    rows[1]["sdev"]["W"] += 1
    rows[0]["jdev"]["W"] = 26
    assert b2.choose(rows, s) == 3
    rows[2]["old_loss"] = .023
    assert b2.choose(rows, s) is None
    rows[0]["sdev"]["rows"] -= 1
    with pytest.raises(ValueError):
        b2.choose(rows, s)


def test_no_candidate_cannot_enter_any_gate():
    path = ROOT / "training/runs/judge-q3r-0.6b-20261214-b1-3080-1"
    if not (path / "selection/selection.json").exists():
        pytest.skip("run not archived here")
    with pytest.raises(ValueError, match="missing frozen selection"):
        gate.candidate(path)


def test_service_multiple_rounds_and_order():
    import run
    fixture = dict(facts=[dict(id="a"), dict(id="b")], queries=[dict(id="x", targets=["a", "b"])])
    def report(last):
        rows = [dict(qid="x", shown=shown, tail=[], pointers=[], ms=1.0) for shown in [["a"], ["a"], last]]
        return dict(semantic=dict(device="cuda", judge_loaded=True, reminder_loaded=True),
                    fixture_sha256=gate.digest(fixture), repeats=3, rows=rows, summary=run.summarize(rows, fixture, 3))
    both = [report(["a"]), report(["b", "a"])]
    results = gate.service_rows("test", fixture, both)
    assert results[2][0]["gained_at5"] == ["b"] and not results[2][0]["lost_at5"]
    both[0]["rows"][-1]["qid"] = "y"
    with pytest.raises(ValueError):
        gate.service_rows("test", fixture, both)
