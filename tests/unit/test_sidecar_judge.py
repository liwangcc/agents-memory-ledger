"""What the judge reads and how its pointers are listed, without torch: the model, the vectors and the judge's logits
are stand-ins. The sidecar (engine/semantic/managed_server.py) reads the block and the 5 closest on CUDA, 1
elsewhere, in the strict reading, and on request the generic reading of the facts it is given; the wrapper's rule
(engine/semantic/judged_recall.py) lists the strict one's near misses as pointers. Why: tests/JUDGE-PAIRS-OFFLINE.md,
with Codex's timing on the real store (TEST-HANDOFF section 8)."""
import importlib.util
import json
import os
import sqlite3
from io import BytesIO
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


def test_the_pointers_are_the_two_best_near_misses_of_the_strict_reading():
    """A fact the judge read and did not show is listed when its reading is near enough and it is close by cosine:
    the two best by the reading. One it found far off, or did not read, is not listed however close it is. A strong
    full-text match doesn't suppress pointers to other facts."""
    rule = load("judged_recall")

    def pointers(*strict, cos=0.8):
        rows = [{"fact_id": n, "cos": cos, "rank": n - 1, **({} if s is None else {"strict": s})}
                for n, s in enumerate(strict, 1)]
        return rule.decide(rows, [], set(), True, 0.55, 7, lambda _fact: True)

    assert pointers(-9.0, -1.5, -9.0, None) == ([], [])  # nothing near: no line, however close by cosine
    assert pointers(-9.0, -0.8, 0.5, -0.2, None) == ([], [3, 4])  # the two best, best first
    assert pointers(-9.0, -0.5, cos=0.39) == ([], [])  # near by the reading, far by cosine
    assert pointers(9.0, -9.0, -0.5) == ([1], [3])


def test_a_full_block_keeps_a_near_miss_as_a_pointer_only_on_semantic_queries():
    rule = load("judged_recall")
    base = [1, 2, 3, 4, 5]
    rows = [{"fact_id": n, "rank": n - 1, "cos": 0.8, "strict": 9.0} for n in base]
    rows += [{"fact_id": 36, "rank": 5, "cos": 0.65, "strict": -0.5}, {"fact_id": 37, "rank": 6, "cos": 0.65}]
    for ask, expected in ((True, [36]), (False, [])):
        shown, pointers = rule.decide(rows, base, set(base), ask, 0.55, len(base), lambda _: True)
        assert shown == base
        assert pointers == expected


def test_two_hop_candidates_bridge_rare_tokens_and_drop_hubs():
    rule = load("judged_recall")
    split = lambda tags: ([], [t.strip() for t in tags.replace("keywords:", "").split(",") if t.strip()])
    rows = [
        {"fact_id": 1, "content": "BlueWhale integration tests run on pg-amber-02.", "tags": "keywords: BlueWhale, pg-amber-02, commonhub"},
        {"fact_id": 2, "content": "pg-amber-02 runs offline backups Friday 16:00 on port 55432.", "tags": "keywords: pg-amber-02, 55432"},
        {"fact_id": 3, "content": "pg-amber-02 NVMe invoice is FIN-2025-883.", "tags": "keywords: pg-amber-02, invoice"},
        *[
            {"fact_id": n, "content": f"Unrelated commonhub note {n}.", "tags": "keywords: commonhub"}
            for n in range(4, 15)
        ],
    ]
    index = rule.build_two_hop_index(rows, split)
    cands = rule.two_hop_candidates([1], index)
    assert set(cands) == {2, 3}, cands  # linked by rare pg-amber-02; hub commonhub (df=12 > max_df=5) is dropped


def test_two_hop_pick_enforces_strict_threshold_and_cap():
    rule = load("judged_recall")
    rows = [
        {"fact_id": 2, "strict": 6.5},
        {"fact_id": 3, "strict": -3.8},
        {"fact_id": 4, "strict": 2.9},  # below TWO_HOP_STRICT (3.0)
        {"fact_id": 5, "strict": 4.2},
        {"fact_id": 6, "strict": 5.1},
    ]
    assert rule.two_hop_pick(rows, limit=5, addable=lambda _: True) == [2, 6]  # capped at TWO_HOP_MAX_ADDED (2)
    assert rule.two_hop_pick(rows, limit=1, addable=lambda _: True) == [2]  # bounded by remaining cap
    assert rule.two_hop_pick(rows, limit=5, addable=lambda fid: fid != 2) == [6, 5]


def test_two_hop_equal_scores_have_a_stable_cutoff():
    rule = load("judged_recall")
    # Every clue links exactly one other fact. Reverse the iteration order without relying on PYTHONHASHSEED.
    links = {str(i): {1, i} for i in range(2, 10)}
    freq = dict.fromkeys(links, 2)
    for clues in (list(links), list(reversed(links))):
        assert rule.two_hop_candidates([1], (links, {1: clues}, freq, 9)) == [2, 3, 4, 5, 6, 7]


def test_second_pass_scores_only_eligible_ids_in_request_order(server, monkeypatch):
    with sqlite3.connect(server.DB) as conn:
        conn.execute("CREATE TABLE facts (fact_id INTEGER PRIMARY KEY, content TEXT, tags TEXT, trust_score REAL)")
        conn.executemany("INSERT INTO facts VALUES (?, ?, '', ?)",
                         [(1, "first", 0.6), (2, "below trust", 0.1), (3, "third", 0.9), (4, "other", 0.7)])
    given = []

    def score(query, docs, reading="strict"):
        given.extend(docs)
        return {reading: [5.25, -1.5]}

    monkeypatch.setattr(server, "judge_scores", score)
    monkeypatch.setattr(server, "current_vector", lambda _: pytest.fail("unneeded vector scan"))
    server.STATE.update(ready=True, judge=object(), model=None)
    payload = json.dumps({"ids": [3, 1, 2, 3, 99], "query": "context", "k": 0, "min_trust": 0.3,
                          "scores_only": True}).encode()
    answers = []
    request = SimpleNamespace(path="/judge", headers={"Content-Length": str(len(payload))}, rfile=BytesIO(payload),
                              _send=lambda code, body: answers.append((code, body)))
    server.Handler.do_POST(request)
    assert answers[0][0] == 200
    assert given == ["third", "first"]
    assert answers[0][1]["facts"] == [{"fact_id": 3, "strict": 5.25}, {"fact_id": 1, "strict": -1.5}]


@pytest.mark.parametrize("invalid", [
    [{"fact_id": 4, "strict": 9.0}],  # in the store, outside the requested batch
    [{"fact_id": 2, "strict": 9.0}, {"fact_id": 2, "strict": 8.0}],
    [{"fact_id": 2.5, "strict": 9.0}],
    [{"fact_id": 2, "strict": float("inf")}],
    [{"fact_id": 2, "strict": "9.0"}],
])
def test_two_hop_unusable_response_keeps_the_first_pass(memory, monkeypatch, invalid):
    provider = memory.provider
    rule = memory._engine.judged_recall
    monkeypatch.setattr(rule, "two_hop_candidates", lambda *_, **__: [2])
    monkeypatch.setattr(provider, "transport", lambda *_: {"facts": invalid})
    facts = {i: dict(row) for i, row in enumerate(provider.store.read("SELECT * FROM facts ORDER BY fact_id"), 1)}
    assert provider._two_hop_expand("query", "s", 1, [1], facts.get, 5, 1.0) == []


def test_two_hop_screens_bridge_text_before_truncation(memory, monkeypatch):
    provider = memory.provider
    rule = memory._engine.judged_recall
    monkeypatch.setattr(rule, "two_hop_candidates", lambda *_, **__: [2])
    calls = []
    monkeypatch.setattr(provider, "transport", lambda route, body, timeout: calls.append(body))
    facts = {r["fact_id"]: dict(r) for r in provider.store.read("SELECT * FROM facts")}
    query = "Where is the spare greenhouse key?"
    facts[1]["content"] = "Authorization: Bearer synthetic1234567"
    # Only a fragment of the value would fit in the contextual query.
    full = rule.two_hop_query(query, [facts[1]])
    monkeypatch.setattr(rule, "TWO_HOP_MAX_CONTEXT_CHARS", len(full) - 10)
    assert not memory._engine.secret_in(rule.two_hop_query(query, [facts[1]]))
    assert provider._two_hop_expand(query, "s", 1, [1], facts.get, 5, 1.0) == []
    assert calls == []


def test_two_hop_end_to_end_on_cuda_and_failsafe_on_error(tmp_path):
    from agents_memory_ledger.core import Memory

    def build_mem(device: str, *, two_hop: bool = True, fail_hop2: bool = False):
        calls = []

        def transport(route, body, timeout):
            if route == "/health":
                return {"ok": True, "judge": True, "device": device, "store_id": "s", "keep": False}
            if route == "/sync":
                return {"remaining": 0, "embedded": 0, "facts": 3}
            if route == "/judge":
                calls.append(body)
                if body.get("k", 0) == 0:  # Hop-2 contextual judge pass
                    if fail_hop2:
                        raise TimeoutError("hop2 slow")
                    assert "[Already recalled]" in body["query"]
                    return {"facts": [
                        {"fact_id": fid, "strict": 6.5 if fid == leaf else -3.8}
                        for fid in body["ids"]
                    ]}
                # Hop-1 pass: return bridge only
                return {"facts": [{"fact_id": fid, "cos": 0.9, "rank": 0, "strict": 5.0 if fid == bridge else -5.0}
                                  for fid in set(body["ids"]) | {bridge}]}
            return {}

        settings = {"db_path": str(tmp_path / f"{device}_{two_hop}_{fail_hop2}.db"),
                    "semantic_enabled": True, "semantic_judge": True, "semantic_two_hop": two_hop}
        mem = Memory(tmp_path / f"dir_{device}_{two_hop}_{fail_hop2}", settings)
        mem.provider.transport = transport
        mem._ask = transport
        bridge = mem.call("fact_store", {"action": "add", "title": "BlueWhale DB", "origin": "said",
                                         "content": "BlueWhale integration DB runs on pg-amber-02.",
                                         "keywords": ["BlueWhale", "pg-amber-02"]}, agent="test")["fact_id"]
        leaf = mem.call("fact_store", {"action": "add", "title": "pg-amber-02 rules", "origin": "said",
                                       "content": "pg-amber-02 backs up Friday 16:00 on port 55432.",
                                       "keywords": ["pg-amber-02", "55432"]}, agent="test")["fact_id"]
        noise = mem.call("fact_store", {"action": "add", "title": "pg-amber-02 invoice", "origin": "said",
                                        "content": "pg-amber-02 NVMe invoice is FIN-2025-883.",
                                        "keywords": ["pg-amber-02", "invoice"]}, agent="test")["fact_id"]
        return mem, calls, bridge, leaf, noise

    # 1. CUDA + two_hop=True: recalls bridge + leaf, suppresses same-bridge noise
    mem, calls, bridge, leaf, noise = build_mem("cuda", two_hop=True)
    try:
        res = mem.recall("Running BlueWhale integration tests Friday afternoon, what port?", agent="test",
                         session_id="s1", source="explicit")
        assert res["fact_ids"] == [bridge, leaf], res
        assert noise not in res["fact_ids"]
        assert not res["degraded"] and len(calls) == 2
    finally:
        mem.close()

    # 2. CPU: never triggers second /judge pass
    mem, calls, bridge, leaf, _ = build_mem("cpu", two_hop=True)
    try:
        res = mem.recall("Running BlueWhale integration tests Friday afternoon, what port?", agent="test",
                         session_id="s2", source="explicit")
        assert res["fact_ids"] == [bridge] and len(calls) == 1
    finally:
        mem.close()

    # 3. CUDA + two_hop=False: opt-out respected
    mem, calls, bridge, _, _ = build_mem("cuda", two_hop=False)
    try:
        res = mem.recall("Running BlueWhale integration tests Friday afternoon, what port?", agent="test",
                         session_id="s3", source="explicit")
        assert res["fact_ids"] == [bridge] and len(calls) == 1
    finally:
        mem.close()

    # 4. Hop-2 timeout/failure is strictly fail-safe: keeps Hop-1 result and degraded stays False
    mem, calls, bridge, _, _ = build_mem("cuda", two_hop=True, fail_hop2=True)
    try:
        res = mem.recall("Running BlueWhale integration tests Friday afternoon, what port?", agent="test",
                         session_id="s4", source="explicit")
        assert res["fact_ids"] == [bridge] and not res["degraded"] and len(calls) == 2
    finally:
        mem.close()


@pytest.mark.parametrize("strict,known,given", [(3.0, True, True), (2.9, True, False), (9.0, False, False)])
def test_a_judge_this_sure_overrules_the_names(memory, monkeypatch, strict, known, given):
    """The fact lacks the name in the message: a cosine cannot tell whose fact it is, a judge that reads both can."""
    provider, rule = memory.provider, memory._engine.judged_recall
    profile, adapter = next(iter(rule.OVER_NAMES))
    fact = provider.store.read("SELECT fact_id FROM facts WHERE content LIKE '%telescope%'")[0]["fact_id"]

    def transport(route, body, timeout):
        if route == "/health":
            return {"ok": True, "judge": True, "device": "cuda", "store_id": "s"}
        return {"facts": [{"fact_id": fact, "cos": 0.8, "rank": 0, "strict": strict}], "judge_profile": profile,
                "judge_adapter_sha256": adapter if known else "another"} if route == "/judge" else {}

    monkeypatch.setattr(provider, "transport", transport)
    monkeypatch.setattr(provider, "_judge", True)
    monkeypatch.setattr(provider, "_judge_status", lambda: transport("/health", {}, 1))
    asked = "The stargazing instrument that Peter borrowed went back, where does it live now?"
    out = provider._judge_block(asked, "s", 1, [], ([], set()), {})
    assert [f["fact_id"] for f in out[0]] == ([fact] if given else [])


@pytest.mark.parametrize("rank,best,own,known,given", [
    (0, 7.2, -0.9, True, [1]), (0, 7.0, -0.9, True, [1, 2]),  # the closest, below 0: more than 8 behind; within 8
    (3, 4.2, -0.9, True, [1]), (3, 4.0, -0.9, True, [1, 2]),  # given for a word it shares: more than 5 behind; within 5
    (0, 9.0, 0.1, True, [1, 2]), (3, 9.0, 0.1, True, [1, 2]),  # its own reading carries it, however far behind
    (0, 7.2, -0.9, False, [1, 2])])  # another judge: not measured
def test_a_fact_needs_its_own_reading_once_another_reads_far_better(memory, rank, best, own, known, given):
    rule = memory._engine.judged_recall
    profile, adapter = next(iter(rule.FAR_BEHIND))
    rows = [{"fact_id": 2, "cos": 0.8, "rank": rank, "strict": own}, {"fact_id": 1, "cos": 0.7, "rank": 1, "strict": best}]
    ids, listed = rule.decide(rows, [], {2}, True, .55, 7, lambda _: True, profile,
                              judge_adapter_sha256=adapter if known else "another")
    assert sorted(ids) == given and listed == [i for i in (2,) if i not in given]  # a near miss is still listed


def test_a_judge_may_have_its_own_bonus_for_the_closest_and_for_a_word_in_common(memory, monkeypatch):
    rule = memory._engine.judged_recall
    profile, adapter = judge = next(iter(rule.FAR_BEHIND))
    rows = [{"fact_id": 1, "cos": .6, "rank": 0, "strict": -3.0}, {"fact_id": 2, "cos": .5, "rank": 1, "strict": -.5}]
    given = lambda: rule.decide(rows, [], {2}, True, .5, 7, lambda _: True, judge_profile=profile, judge_adapter_sha256=adapter)[0]
    assert sorted(given()) == [1, 2]  # one for being the closest, one for the word
    before = [rule.probability(1.0, w, c) for w in (False, True) for c in (False, True)]
    monkeypatch.setitem(rule.BONUS, judge, (-1.0, 1.0))
    assert given() == [] and rule.probability(1.0, False, False, judge) == before[0] and rule.probability(1.0, True, True, judge) < before[3]
    assert [rule.probability(1.0, w, c) for w in (False, True) for c in (False, True)] == before  # any other judge


def test_a_judge_may_have_its_own_limits_for_longer_messages(memory, monkeypatch):
    rule = memory._engine.judged_recall
    judge = next(iter(rule.FAR_BEHIND))
    known = dict(zip(("judge_profile", "judge_adapter_sha256"), judge))
    short, long = "a" * rule.LONG, "a" * (rule.LONG + 1)
    assert rule.says("去 a6000") == 8 and rule.says("") == 0
    assert rule.by_length(known, long) is known  # it has none
    monkeypatch.setitem(rule._SHOW, (judge[0], judge[1] + rule.LONGER), .99)
    assert rule.by_length(known, short) is known and rule.by_length(known, "字" * (rule.LONG // 2)) is known
    assert rule.by_length(known, long) == {**known, "judge_adapter_sha256": judge[1] + rule.LONGER} and known["judge_adapter_sha256"] == judge[1]
    assert rule.by_length({"judge_profile": None}, long) == {"judge_profile": None} and rule.by_length({}, long) == {}


@pytest.mark.parametrize("asked, given", [("Where does the instrument that Peter borrowed live now, after it went back?", True), ("Where is Peter's telescope now?", False),
                                          ("Where will Peter's telescope be tomorrow (Tuesday December 29)?", False)])  # the date is no word of theirs
def test_a_longer_message_is_held_to_the_limits_for_longer_ones(memory, monkeypatch, asked, given):
    provider, rule = memory.provider, memory._engine.judged_recall
    profile, adapter = next(iter(rule.OVER_NAMES))
    fact = provider.store.read("SELECT fact_id FROM facts WHERE content LIKE '%telescope%'")[0]["fact_id"]
    health = {"ok": True, "judge": True, "device": "cuda", "store_id": "s"}
    answer = {"facts": [{"fact_id": fact, "cos": 0.8, "rank": 0, "strict": 1.5}], "judge_profile": profile, "judge_adapter_sha256": adapter}
    monkeypatch.setattr(provider, "transport", lambda route, body, timeout: health if route == "/health" else answer if route == "/judge" else {})
    monkeypatch.setattr(provider, "_judge", True)
    monkeypatch.setattr(provider, "_judge_status", lambda: health)
    assert provider._judge_block(asked, "s", 1, [], ([], set()), {})[0] == []  # the fact lacks the name, and 1.5 is not sure enough
    own = (profile, adapter + rule.LONGER)
    monkeypatch.setitem(rule._SHOW, own, .10)
    monkeypatch.setitem(rule.OVER_NAMES, own, 1.0)
    assert [f["fact_id"] for f in provider._judge_block(asked, "s", 1, [], ([], set()), {})[0]] == [fact] * given


def test_what_counts_as_reading_low_may_be_the_judges_own(memory, monkeypatch):
    rule = memory._engine.judged_recall
    judge = next(iter(rule.FAR_BEHIND))
    assert not rule.far_behind(judge, .3, 9.0, False)  # over 0: it stands, however far behind
    monkeypatch.setitem(rule.FAR_BEHIND, judge, (8.0, 5.0, .5))
    assert rule.far_behind(judge, .3, 9.0, False) and not rule.far_behind(judge, .5, 9.0, False)
    assert not rule.far_behind(judge, .3, 5.0, False)  # not far


@pytest.mark.parametrize("base", [[], [2]])  # found by its meaning; found by the words, in the base's block
def test_a_fact_far_behind_is_not_given_a_turn_later_instead(memory, base):
    """The better fact was given a turn ago and is not given again: the other is no better for that."""
    rule = memory._engine.judged_recall
    profile, adapter = next(iter(rule.FAR_BEHIND))
    rows = [{"fact_id": 2, "cos": 0.8, "rank": 0, "strict": -0.5}, {"fact_id": 1, "cos": 0.7, "rank": 1, "strict": 8.0}]
    first, later = (rule.decide(rows, base, set(), True, .55, 7, addable, profile, judge_adapter_sha256=adapter)[0]
                    for addable in (lambda _: True, lambda fact: fact != 1))
    assert first == [1] and later == []


def test_a_fact_that_fell_far_behind_holds_no_place(memory):
    """Two places: the closest fact would have taken the second on its bonus."""
    rule = memory._engine.judged_recall
    profile, adapter = next(iter(rule.FAR_BEHIND))
    rows = [{"fact_id": n, "cos": 0.6, "rank": n, "strict": s} for n, s in ((0, -2.5), (1, 6.0), (2, 0.2))]
    assert rule.decide(rows, [], set(), True, .55, 2, lambda _: True, profile, judge_adapter_sha256=adapter)[0] == [1, 2]


def test_the_service_and_the_sidecar_take_a_port_without_looking_up_the_hosts_name(server, monkeypatch):
    """macOS can take half a minute over it, and a client waits 30 seconds for the service."""
    from agents_memory_ledger import service

    def looked_up(*_):
        raise AssertionError("looked up")
    monkeypatch.setattr("socket.getfqdn", looked_up)
    for server in (service._Server, server.Server):
        with server(("127.0.0.1", 0), None) as bound:
            assert bound.server_port == bound.socket.getsockname()[1]
