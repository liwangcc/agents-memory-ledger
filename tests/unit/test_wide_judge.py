"""The optional explicit-only path must never change a concurrent turn's model."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest

from agents_memory_ledger import config, sidecar
from agents_memory_ledger.engine.semantic import judged_recall, wide_judge as wide, wide_recall
from test_core import BY_WORDS, semantic_memory
from test_instinct import configured, module
from test_wide_recall import asked

E2 = "3947ae4f25ac403316082b3ba9521a5969d6bf2954dc83f7c2701550b91b2fa2"


def test_threshold_is_specific_to_measured_second_epoch():
    assert judged_recall._SHOW["instinct-2b-int8", E2] == .10
    assert ("instinct-2b-bf16", E2) not in judged_recall._SHOW
    assert judged_recall.ADD == judged_recall.KEEP == .20


@pytest.mark.parametrize("enabled,explicit", [(False, False), (True, False), (False, True), (True, True)])
def test_hs_only_by_request(monkeypatch, tmp_path, enabled, explicit):
    settings = configured(tmp_path, **{"models.reranker.enabled": enabled, "recall.explicit_wide": explicit,
                                       "models.reranker.wide_hs": "hs"})
    monkeypatch.setenv("SEMANTIC_WIDE_HS", "inherited")
    monkeypatch.setattr(sidecar, "health", lambda *a, **kw: None)
    monkeypatch.setattr(sidecar.subprocess, "Popen", lambda *a, **kw: SimpleNamespace(pid=1, env=kw["env"]))
    env = sidecar.start(settings).env
    assert env.get("SEMANTIC_WIDE_HS") == (str(tmp_path / "hs") if explicit else None)
    engine = config.engine_settings(settings)
    assert bool(engine.get("semantic_wide_hs")) == explicit
    assert bool(engine.get("semantic_judge")) == enabled


def test_failed_load_does_not_replace_or_unload_judge(monkeypatch):
    def broken(*args):
        raise ValueError("load")
    monkeypatch.setattr(wide, "CrossEncoder", broken)
    original = object()
    state = dict(device="cuda", judge=original, judge_adapter_sha256=E2)
    wide.load(state, "bad", wide.INSTINCT[1], True, lambda *a: None)
    assert state["judge"] is original and state["hs"] is None and not wide.health(state)["wide_profile"]
    wide.load(state, "bad", wide.INSTINCT[1], False, lambda *a: None)
    assert not wide.health(state)["wide_profile"]
    state.update(judge=None, judge_adapter_sha256=None)
    wide.load(state, "bad", wide.INSTINCT[1], True, pytest.fail)
    assert not wide.health(state)["wide_profile"]


def test_the_4b_serves_no_wide_search(monkeypatch):
    """Its LoRA cannot be taken off, and how close to the best its readings have to be was not measured: a search goes the way of a message."""
    monkeypatch.setattr(wide, "CrossEncoder", lambda *a: pytest.fail("hs a second time"))
    state = dict(device="cuda", judge=object(), judge_adapter_sha256="packed")
    wide.load(state, "hs", "instinct-4b-int4", True, pytest.fail)
    assert state["hs"] is None and not wide.health(state)["wide_profile"]
    assert not any(profile == "instinct-4b-int4" for profile, _ in wide_recall.RULES)


def test_cascade_reads_only_twenty_and_returns_only_base_logits():
    layer = SimpleNamespace(enabled=True)
    model = SimpleNamespace(recall_projections=[layer])
    state = dict(judge=(None, model), wide_profile=wide.INSTINCT[1], hs=lambda q, docs: list(range(len(docs))))
    def judge(q, docs):
        assert not layer.enabled and docs == [str(i) for i in range(71, 51, -1)]
        return {"strict": [-v for v in range(20)]}
    ids, scores = wide.score(state, "q", list(range(72)), list(map(str, range(72))), judge)
    assert layer.enabled and ids == list(range(71, 51, -1)) and scores[-1] == -19
    assert wide_recall.dense_budget(1000, 60) == 60


@pytest.mark.parametrize("values", [[], [float("nan")], [0, 1]])
def test_bad_scores_restore_adapter(values):
    layer = SimpleNamespace(enabled=True)
    model = SimpleNamespace(recall_projections=[layer])
    state = dict(judge=(None, model), wide_profile=wide.INSTINCT[0], hs=None)
    with pytest.raises(ValueError, match="Bad wide"):
        wide.score(state, "q", [1], ["d"], lambda *args: {"strict": values})
    assert layer.enabled


def test_concurrent_judge_reads_only_with_adapter(monkeypatch, tmp_path):
    monkeypatch.setattr("sys.path", list(__import__("sys").path))
    monkeypatch.setattr("os.environ", dict(__import__("os").environ))
    monkeypatch.setenv("SEMANTIC_DB", str(tmp_path / "unused"))
    monkeypatch.setenv("SEMANTIC_STORE_ID", "test")
    server = module("managed_server")
    layer = SimpleNamespace(enabled=True)
    model = SimpleNamespace(recall_projections=[layer])
    server.STATE.update(judge=(None, model), model=SimpleNamespace(encode=lambda *a, **k: [[1.0]]),
                        wide_profile=wide.INSTINCT[1], hs=None)
    server.read_facts = lambda *a: [dict(fact_id=1, content="text", tags="keywords: word", trust_score=1)]
    server.current_vector = lambda f: None
    started, unblock, other = Event(), Event(), Event()
    def score(query, docs, reading="strict"):
        assert docs == ["text\nKeywords: word"]
        if query == "wide":
            assert not layer.enabled
            started.set()
            assert unblock.wait(5)
            raise RuntimeError("inference")
        assert layer.enabled
        return {"strict": [5]}
    server.judge_scores = score
    def push():
        other.set()
        return server.score_ids("push", [1], .3)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(server.rank_and_judge, "wide", [1], 1, .3, wide=True)
        assert started.wait(5)
        second = pool.submit(push)
        assert other.wait(5) and not second.done()
        unblock.set()
        with pytest.raises(RuntimeError, match="inference"):
            first.result()
        assert second.result()[0]["strict"] == 5


@pytest.mark.parametrize("solo", [True, False])
@pytest.mark.parametrize("failure", ["", "timeout", "bad identity", "bad reading", "500"])
def test_http_search_and_fallback_are_explicit_only(tmp_path, monkeypatch, solo, failure):
    mem, http, key = semantic_memory(tmp_path, judge=not solo)
    try:
        provider = mem.provider
        provider._wide = provider._wide_hs = True
        profile = wide.HS if solo else wide.INSTINCT[0]
        provider._judge_health_until = float("inf")
        provider._judge_health = dict(ok=True, device="cpu" if solo else "cuda", judge=not solo,
                                      judge_profile=None if solo else profile, judge_adapter_sha256=None if solo else E2,
                                      wide_profile=profile, wide_adapter_sha256=None,
                                      wide_prefilter=None if solo else wide.HS)
        answer = dict(judge_profile=profile, judge_adapter_sha256=None, wide_prefilter=None if solo else wide.HS,
                      pool=1, facts=[dict(fact_id=key, strict=9)])
        if failure == "bad identity":
            answer["judge_adapter_sha256"] = E2
        if failure == "bad reading":
            answer["facts"] = []
        http.answers["/wide"] = (500, {}) if failure == "500" else answer
        orig = provider.transport
        def request(route, body, timeout):
            if failure == "timeout" and route == "/wide":
                raise TimeoutError()
            return orig(route, body, timeout)
        monkeypatch.setattr(provider, "transport", request)
        result = asked(mem)
        assert result["fact_ids"] == [key] and not result["degraded"]
        if failure != "timeout":
            assert "/wide" in http.asked
        if failure:
            assert ("/judge" in http.asked) == (not solo)
        else:
            assert result["stages"]["judge"] == "ran" and http.lookups() == ["/wide"]
        assert not provider._judge_paused
        http.asked.clear()
        mem.recall(BY_WORDS, agent="synthetic", session_id="turn", source="person")
        assert "/wide" not in http.asked and ("/judge" in http.asked) == (not solo)
    finally:
        mem.close()
        http.close()
