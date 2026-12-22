"""Exercise the actual decision wrapper, candidate identity and source registration."""
import hashlib
from pathlib import Path
import runpy
import sys
import tempfile

import pytest

from agents_memory_ledger.engine.semantic import judged_recall as rule

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
import profile_replay as replay
import scenario_features as features
from scenario_keywords import load

E2 = "3947ae4f25ac403316082b3ba9521a5969d6bf2954dc83f7c2701550b91b2fa2"
LARGE = "db39cba3acb750d7c20de26e97455668d32105022afe242c70142392b902e01e"


def test_exact_profile_and_checkpoint_required():
    x = [dict(fact_id=3, strict=0.0, rank=1, cos=.68)]
    args = (x, [], set(), True, .55, 7, lambda _: True)
    assert rule.decide(*args) == ([], [3])
    assert rule.decide(*args, "instinct-2b-int8", judge_adapter_sha256=E2) == ([3], [])
    for profile, adapter in (("instinct-2b-int8", None), (None, E2), ("instinct-2b-bf16", E2),
                             ("instinct-2b-int8", "unknown"), ([], {})):
        assert rule.decide(*args, judge_profile=profile, judge_adapter_sha256=adapter) == rule.decide(*args)
    x[0]["strict"] = 2.0
    assert rule.decide(*args)[0] == [3]
    assert rule.decide(*args, "instinct-2b-bf16", judge_adapter_sha256=LARGE)[0] == []
    assert rule.decide(x, [3], set(), True, .55, 7, lambda _: True,
                       "instinct-2b-bf16", judge_adapter_sha256=LARGE)[0] == []
    assert (rule.ADD, rule.KEEP) == (.2, .2)


def test_real_tracer_forwards_profile_and_digest(monkeypatch):
    from agents_memory_ledger.engine.semantic import SemanticHolographicProvider as Provider
    with tempfile.TemporaryDirectory(prefix="ledger-sdev-") as tmp:
        trace = Path(tmp) / "trace.jsonl"
        monkeypatch.setattr(sys, "argv", ["x", "trace", str(trace), "service", "run", "--data-dir", tmp])
        def fake_block(self, query, *args):
            rows = [dict(fact_id=1, cos=.65, rank=1, strict=0.0)]
            return rule.decide(rows, [], set(), True, .55, 7, lambda _: True, "instinct-2b-int8",
                               judge_adapter_sha256=E2)
        def stub_main(*args, **kwargs):
            assert Provider._judge_block(None, "synthetic question") == ([1], [])
        monkeypatch.setattr(Provider, "_judge_block", fake_block)
        monkeypatch.setattr(runpy, "run_module", stub_main)
        features.traced_service()
        row = load(trace)
        assert row["judge_profile"] == "instinct-2b-int8" and row["judge_adapter_sha256"] == E2
        assert row["decision"] == [[1], []]


def test_profile_lock_and_historical_provenance(monkeypatch, tmp_path):
    link = replay.verified()
    assert link["original"][replay.RULE] != link["current"][replay.RULE]
    assert replay.matches(replay.ROOT / replay.RULE, link["original"][replay.RULE])
    for file in (replay.REGISTRATION.name, *(name for name, _ in replay.SUCCESSORS)):  # every generation stays known
        for name, digest in load(replay.SPEC / file)["current"].items():
            assert replay.matches(replay.ROOT / name, digest), (file, name)
    with pytest.raises(ValueError, match="unknown profile replay origin"):
        replay.matches(replay.ROOT / replay.RULE, "0" * 64)
    fake = tmp_path / "changed.json"
    fake.write_bytes(replay.REGISTRATION.read_bytes() + b"\n")
    monkeypatch.setattr(replay, "REGISTRATION", fake)
    with pytest.raises(ValueError, match="registration changed"):
        replay.verified()


def test_adapter_identity_in_both_file_formats(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "modules", dict(sys.modules))
    monkeypatch.setattr("os.environ", dict(__import__("os").environ))
    monkeypatch.setenv("SEMANTIC_DB", str(tmp_path / "unused.db"))
    monkeypatch.setenv("SEMANTIC_STORE_ID", "test")
    mod = runpy.run_path(str(replay.ROOT / replay.RULE).replace("judged_recall.py", "managed_server.py"))
    digest = mod["_judge_digest"]
    file = tmp_path / "adapter_model.safetensors"
    file.write_bytes(b"offline fixture")
    assert digest(tmp_path) == digest(file) == hashlib.sha256(file.read_bytes()).hexdigest()
    assert digest("") is None
