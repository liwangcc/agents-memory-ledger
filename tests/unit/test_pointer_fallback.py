"""Exercise the offline policy without model weights or the archived data."""
from copy import deepcopy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
import probe_pointers as probe
import probe_pointer_service as service

rule = probe.rule
policy = probe.policy


def pair():
    return [dict(fact_id=1, rank=0, cos=.60, strict=-4.), dict(fact_id=2, rank=1, cos=.57, strict=-2.)]


def solo():
    return [dict(fact_id=1, rank=0, cos=.56, strict=-3.), dict(fact_id=2, rank=1, cos=.45, strict=-5.)]


def run(facts, *, ask=True, base=(), words=frozenset({1, 2}), denied=(), full=None, ptr=None):
    def allowed(fid):
        return fid not in denied

    full = [] if full is None else full
    ptr = [] if ptr is None else ptr
    original = deepcopy((facts, full, ptr))
    result = policy.supplement(rule, facts, base, words, ask, allowed, full, ptr)
    assert original == (facts, full, ptr)
    return result


def test_additions_only_in_fused_order_and_preserve_old_slots():
    assert run(pair()) == ("pair", [1, 2])
    assert run(pair(), full=[1]) == ("pair", [2])
    assert run(pair(), ptr=[2]) == ("pair", [1])
    assert run(pair(), ptr=[99]) == ("pair", [1])
    assert not run(pair(), ptr=[98, 99])[1]
    assert not run(pair(), full=[1], ptr=[2])[1]


@pytest.mark.parametrize("options", [
    dict(ask=False), dict(words={1}), dict(words={2}), dict(denied={2}, base=[2]),
    dict(denied={1}), dict(denied={1}, full=[1], base=[1]),
])
def test_pair_requires_all_checks(options):
    assert not run(pair(), **options)[1]


@pytest.mark.parametrize("field,value", [
    ("strict", float("nan")), ("strict", -4.1), ("cos", None), ("cos", .32), ("cos", float("inf")),
    ("rank", None), ("rank", -1), ("rank", True), ("rank", 0), ("rank", 3), ("fact_id", 1),
])
def test_bad_second_member_or_duplicate_is_not_a_pair(field, value):
    facts = pair()
    facts[1][field] = value
    assert not run(facts)[1]


def test_scored_neighbours_and_fused_rank_required():
    facts = pair()
    del facts[1]["strict"]
    assert not run(facts)[1]
    assert run(pair() + [dict(fact_id=3, rank=2, cos=.50)])[1] == [1, 2]
    distractor = dict(fact_id=3, rank=2, cos=.50, strict=2.)
    assert not run(pair() + [distractor])[1]
    assert run(pair() + [distractor], denied={3})[1] == [1, 2]


def test_solo_requires_empty_output_and_unique_leader():
    assert run(solo(), words=set()) == ("solo", [1])
    assert not run(solo(), ask=False)[1]
    assert not run(solo(), full=[88])[1]
    assert not run(solo(), ptr=[88])[1]
    assert not run(solo(), denied={1}, base=[1])[1]
    assert not run(solo()[:1])[1]
    assert not run(solo() + [dict(fact_id=3, rank=2, cos=.40, strict=-3.)])[1]
    assert not run([solo()[0], dict(solo()[1], cos=.51)])[1]
    assert not run([dict(solo()[0], cos=.51), dict(solo()[1], cos=.48)])[1]


def test_labels_change_only_accounting_and_receipt_mismatch_is_fatal():
    docs = [dict(key=f["fact_id"], rank=f["rank"], cos=f["cos"], words=True, addable=True, A=f["strict"])
            for f in pair()]
    row = dict(key="x", docs=docs, ask=True, base=[], targets=[1], ok=[2])
    gate = {"records": [{"x": dict(full=[], pointers=[])}]}
    before = probe.replay([row], {}, gate, "A")
    after = probe.replay([dict(row, targets=[], ok=[])], {}, gate, "A")
    assert [e["result"] for e in before["additions"]] == ["target", "allowed"]
    assert [e["result"] for e in after["additions"]] == ["noise", "noise"]
    assert [e["id"] for e in before["additions"]] == [e["id"] for e in after["additions"]]
    with pytest.raises(ValueError, match="replay mismatch"):
        probe.replay([row], {}, {"records": [{"x": dict(full=[1], pointers=[])}]}, "A")


def test_service_diff_checks_order_and_recognizes_noise():
    fixture = {"facts": [dict(id=k) for k in "abc"], "queries": [dict(id="q", targets=["a"])]}

    def receipt(ptr):
        rows = [dict(qid="q", shown=["a"], tail=[], pointers=ptr, ms=1.)]
        return dict(rows=rows, repeats=1, semantic=dict(device="cuda", judge_loaded=True, reminder_loaded=True),
                    summary=service.gate.run.summarize(rows, fixture, 1))

    result = service.compare("example", fixture, receipt(["b"]), receipt(["b", "c"]))
    assert len(result["issues"]) == 1 and result["added"][0]["target"] is False
    with pytest.raises(ValueError, match="displaced pointer"):
        service.compare("example", fixture, receipt(["b"]), receipt(["c", "b"]))
