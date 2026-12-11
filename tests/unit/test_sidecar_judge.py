"""What the judge reads and how its pointers are listed, without torch: the model, the vectors and the judge's logits
are stand-ins. The sidecar (engine/semantic/managed_server.py) reads the block and the 5 closest on CUDA, 1
elsewhere, in the strict reading, and on request the generic reading of the facts it is given; the wrapper's rule
(engine/semantic/judged_recall.py) lists the pointers 2+2 after that second look. Why: tests/JUDGE-PAIRS-OFFLINE.md,
with Codex's timing on the real store (TEST-HANDOFF section 8)."""
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

SEMANTIC = Path(__file__).resolve().parents[2] / "src" / "agents_memory_ledger" / "engine" / "semantic"


def load(name: str):
    spec = importlib.util.spec_from_file_location(f"am_test_{name}", SEMANTIC / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def server(tmp_path, monkeypatch):
    # the module sets some variables and takes the proxy ones out when it loads: a copy keeps the tests' own
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setenv("SEMANTIC_DB", str(tmp_path / "store.db"))
    monkeypatch.setenv("SEMANTIC_STORE_ID", "synthetic")
    monkeypatch.setenv("SEMANTIC_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("SEMANTIC_PORT", "9")  # never the daily sidecar's 8791
    return load("managed_server")


def judge(server, monkeypatch, device: str, ids=(15, 18), k=10, **reading) -> tuple[list, list]:
    """/judge for a message on a store of 20 where fact n is the n-th closest: the rows it answers, and the
    (message, fact) texts the judge was given."""
    facts = [{"fact_id": n, "content": f"Synthetic fact {n}.", "tags": "", "trust_score": 0.5} for n in range(1, 21)]
    given = []

    class Model:
        def encode(self, texts, **_kwargs):
            return np.ones((len(texts), 1), dtype=np.float32)

    def logits(texts):
        given.extend(texts)
        return [0.0] * len(texts)

    monkeypatch.setattr(server, "read_facts", lambda: facts)
    monkeypatch.setattr(server, "current_vector", lambda f: np.array([1.0 - f["fact_id"] / 100], dtype=np.float32))
    monkeypatch.setattr(server, "_judge_whole", logits)
    monkeypatch.setattr(server, "_judge_shared", logits)
    server.STATE.update(model=Model(), device=device, judge=(None, None, 0, 0, device))
    rows, _ = server.rank_and_judge("Where is synthetic fact 3?", list(ids), k, 0.0, **reading)
    return rows, given


def test_on_cuda_the_judge_reads_the_block_and_the_five_closest_once(server, monkeypatch):
    rows, texts = judge(server, monkeypatch, "cuda")
    assert [r["fact_id"] for r in rows] == [15, 18, *range(1, 11)]  # the ten closest still come with their cosine
    assert [r["fact_id"] for r in rows if "strict" in r] == [15, 18, 1, 2, 3, 4, 5], rows
    assert len(texts) == 7 and not [r for r in rows if "generic" in r]  # one reading


def test_elsewhere_the_judge_reads_the_block_and_the_closest_once(server, monkeypatch):
    rows, texts = judge(server, monkeypatch, "cpu")
    assert [r["fact_id"] for r in rows if "strict" in r] == [15, 18, 1] and len(texts) == 3, rows
    assert not [r for r in rows if "generic" in r]


def test_the_generic_reading_reads_only_the_facts_it_is_given(server, monkeypatch):
    rows, texts = judge(server, monkeypatch, "cuda", ids=(7, 9, 2), k=0, reading="generic")
    assert [r["fact_id"] for r in rows] == [7, 9, 2] and all("generic" in r and "strict" not in r for r in rows), rows
    assert len(texts) == 3 and all("retrieve relevant passages" in text for text in texts)


def test_a_sidecar_failure_records_its_location_and_omits_private_text(server, tmp_path, monkeypatch):
    from http.server import BaseHTTPRequestHandler
    from io import BytesIO

    marker = "synthetic private fixture"
    def encode(*args, **kwargs):
        raise ValueError(marker)

    path = tmp_path / "sidecar.log"
    monkeypatch.setenv("SEMANTIC_LOG", str(path))
    server.STATE.update(ready=True, model=SimpleNamespace(encode=encode))
    answers = []
    request = SimpleNamespace(path="/embed", headers={"Content-Length": "2"}, rfile=BytesIO(b"{}"),
                              _send=lambda code, body: answers.append((code, body)))
    server.Handler.do_POST(request)
    assert answers == [(500, {"error": "sidecar request failed"})]
    logged = path.read_text(encoding="utf-8")
    assert "ValueError" in logged and "test_sidecar_judge.py:" in logged and " encode" in logged
    assert marker not in logged
    assert server.Handler.protocol_version == "HTTP/1.1" and BaseHTTPRequestHandler.protocol_version == "HTTP/1.0"


@pytest.mark.parametrize("layers,method", [(["linear_attention", "full_attention"], "_judge_whole"),
                                            (["full_attention"], "_judge_shared")])
def test_cpu_batches_use_a_cache_the_model_supports(server, monkeypatch, layers, method):
    model = SimpleNamespace(config=SimpleNamespace(layer_types=layers))
    server.STATE["judge"] = (None, model, 0, 1, "cpu")
    monkeypatch.setattr(server, method, lambda texts: list(range(len(texts))))
    assert server.judge_scores("query", ["one", "two"]) == {"strict": [0, 1]}


def test_the_pointers_are_two_by_the_generic_reading_then_two_by_cosine():
    """Nothing is shown in full (the strict reading rejects all). The four closest are looked at again: those the
    generic reading passes come first, best first, then the closest by cosine; without that look, the four closest.
    A strong full-text match doesn't suppress pointers to other facts."""
    rule = load("judged_recall")
    rows = [{"fact_id": n, "cos": 0.9 - n / 100, "rank": n - 1, **({"strict": -9.0} if n <= 3 else {})}
            for n in range(1, 9)]
    looked = []

    def generic(scores):
        def read(ids):
            looked.append(ids)
            return scores
        return read

    def pointers(read=None, facts=rows):
        return rule.decide(facts, [], set(), True, 0.55, 7, lambda _fact: True, read)

    assert pointers(generic({3: 0.5, 4: -2.0, 1: -9.0, 2: -9.0})) == ([], [3, 4, 1, 2]) and looked == [[1, 2, 3, 4]]
    assert pointers(generic({1: -9.0, 2: -9.0, 3: -9.0, 4: -9.0})) == ([], [1, 2])  # nothing passes: two by cosine
    assert pointers() == pointers(generic(None)) == pointers(generic({})) == ([], [1, 2, 3, 4])
    looked.clear()
    answered = [{**rows[0], "strict": 9.0}, *rows[1:]]
    assert pointers(generic({4: 1.0, 5: 2.0}), answered) == ([1], [5, 4, 2, 3])
    assert looked == [[2, 3, 4, 5]]


def test_a_full_block_keeps_a_sixth_ranked_pointer_only_on_semantic_queries():
    rule = load("judged_recall")
    base = [1, 2, 3, 4, 5]
    rows = [{"fact_id": n, "rank": n - 1, "cos": 0.8, "strict": 9.0} for n in base]
    rows += [{"fact_id": 36, "rank": 5, "cos": 0.65}, {"fact_id": 37, "rank": 6, "cos": 0.39}]
    for ask, expected in ((True, [36]), (False, [])):
        shown, pointers = rule.decide(rows, base, set(base), ask, 0.55, len(base), lambda _: True)
        assert shown == base
        assert pointers == expected
