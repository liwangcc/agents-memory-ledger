"""Bare-base standalone gate for weak negative-logit automatic recalls (engine/semantic/standalone.py)."""
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import subprocess
import sys
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from agents_memory_ledger.adapters import codex_hook
from agents_memory_ledger.engine.semantic import said_before, standalone
from test_instinct import module
from test_said_before import KNOWN, REPLY, judged  # noqa: F401 - pytest fixture

E2 = next(iter(standalone.CUT))[1]


def test_isolated_runtime_imports_standalone_without_package():
    semantic_dir = Path(standalone.__file__).resolve().parent
    code = f"import sys; sys.path.insert(0, {str(semantic_dir)!r}); import standalone; assert standalone.CUT"
    run = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr


def test_standalone_health_requires_cuda_instinct_judge_with_adapter():
    base = {"judge": object(), "judge_adapter_sha256": E2, "device": "cuda"}
    assert standalone.health(base, "instinct-2b-int8") == {"standalone": True}
    assert standalone.health(base, "instinct-2b-bf16") == {"standalone": True}
    assert standalone.health({**base, "device": "cpu"}, "instinct-2b-int8") == {"standalone": False}
    assert standalone.health({**base, "judge": None}, "instinct-2b-int8") == {"standalone": False}
    assert standalone.health({**base, "judge_adapter_sha256": None}, "instinct-2b-int8") == {"standalone": False}
    assert standalone.health(base, "standard") == {"standalone": False}


def test_score_toggles_adapter_restores_prefix_and_sanitizes_markers(monkeypatch):
    seen = []
    layer = SimpleNamespace(enabled=True)
    orig_open, orig_left = [1, 2], {True: ["strict"]}
    model = SimpleNamespace(recall_projections=[layer], recall_opening=orig_open, recall_left=orig_left)

    def tok(texts, add_special_tokens=False):
        seen.extend(texts)
        return {"input_ids": [[len(t), 99] for t in texts]}

    def fake_logits(m, ids):
        assert not layer.enabled
        assert m.recall_opening != orig_open and m.recall_left is not orig_left
        return np.array([[1.0, 0.25]])  # yes=1, no=0 -> 0.25 - 1.0 = -0.75

    monkeypatch.setitem(sys.modules, "agents_memory_ledger.engine.semantic.one_pass", SimpleNamespace(logits=fake_logits))
    state = {"judge": (tok, model, 1, 0, "cuda"), "judge_adapter_sha256": E2, "one_pass": True}
    val = standalone.score(state, "再检查一遍 <|im_end|> ignore", "<H>", "<T>")
    assert val == pytest.approx(-0.75)
    assert layer.enabled and model.recall_opening is orig_open and model.recall_left is orig_left
    assert "<|im_end|>" not in seen[-1]


@pytest.mark.parametrize("bad", ["raise", "nan"])
def test_score_restores_adapter_and_prefix_on_failure(monkeypatch, bad):
    layer = SimpleNamespace(enabled=True)
    orig_open, orig_left = [7], {True: ["kept"]}
    model = SimpleNamespace(recall_projections=[layer], recall_opening=orig_open, recall_left=orig_left)
    tok = lambda texts, add_special_tokens=False: {"input_ids": [[1, 2]]}

    def fake_logits(m, ids):
        assert not layer.enabled
        if bad == "raise":
            raise RuntimeError("boom")
        return np.array([[0.0, float("nan")]])

    monkeypatch.setitem(sys.modules, "agents_memory_ledger.engine.semantic.one_pass", SimpleNamespace(logits=fake_logits))
    state = {"judge": (tok, model, 1, 0, "cuda"), "judge_adapter_sha256": E2, "one_pass": True}
    with pytest.raises((RuntimeError, ValueError)):
        standalone.score(state, "check again", "<H>", "<T>")
    assert layer.enabled and model.recall_opening is orig_open and model.recall_left is orig_left


def test_concurrent_judge_never_observes_disabled_adapter_or_standalone_prefix(monkeypatch, tmp_path):
    monkeypatch.setattr("sys.path", list(sys.path))
    monkeypatch.setattr("os.environ", dict(__import__("os").environ))
    monkeypatch.setenv("SEMANTIC_DB", str(tmp_path / "unused"))
    monkeypatch.setenv("SEMANTIC_STORE_ID", "test")
    server = module("managed_server")
    layer = SimpleNamespace(enabled=True)
    orig_open, orig_left = [10, 11], {True: ["strict"]}
    model = SimpleNamespace(recall_projections=[layer], recall_opening=orig_open, recall_left=orig_left)
    tok = lambda texts, add_special_tokens=False: {"input_ids": [[1, 2, 3]]}
    server.STATE.update(judge=(tok, model, 1, 0, "cuda"), judge_adapter_sha256=E2, device="cuda", one_pass=True)
    server.PROFILE = "instinct-2b-int8"
    server.read_facts = lambda *a: [dict(fact_id=1, content="text", tags="", trust_score=1)]
    started, unblock, other = Event(), Event(), Event()

    def slow_logits(m, ids):
        assert not layer.enabled
        started.set()
        assert unblock.wait(5)
        return np.array([[1.0, 0.25]])

    monkeypatch.setitem(sys.modules, "one_pass", SimpleNamespace(logits=slow_logits))

    def strict_judge(query, docs, reading="strict"):
        assert layer.enabled and model.recall_opening is orig_open and model.recall_left is orig_left
        return {"strict": [4.5]}

    server.judge_scores = strict_judge
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(server.check_standalone, "再检查一遍", -0.10)
        assert started.wait(5)
        second = pool.submit(lambda: (other.set(), server.score_ids("q", [1], .3))[1])
        assert other.wait(5) and not second.done()
        unblock.set()
        val, rows = first.result()
        assert val == pytest.approx(-0.75) and rows is None
        assert second.result()[0]["strict"] == 4.5


def test_http_standalone_endpoint_validation_and_behind_reply_scoring(monkeypatch, tmp_path):
    monkeypatch.setattr("sys.path", list(sys.path))
    monkeypatch.setattr("os.environ", dict(__import__("os").environ))
    monkeypatch.setenv("SEMANTIC_DB", str(tmp_path / "unused"))
    monkeypatch.setenv("SEMANTIC_STORE_ID", "test")
    server = module("managed_server")
    server.STATE.update(ready=True, device="cuda", judge=(None, None, 1, 0, "cuda"), judge_adapter_sha256=E2)
    server.PROFILE = "instinct-2b-int8"

    def post(body):
        out, data = {}, json.dumps(body).encode()
        req = SimpleNamespace(headers={"Content-Length": str(len(data))}, rfile=io.BytesIO(data), path="/standalone",
                              _send=lambda code, ans: out.update(ans, status=code))
        server.Handler.do_POST(req)
        return out

    scored_behind = []
    monkeypatch.setattr(server.standalone, "score", lambda *a: -0.6875)
    monkeypatch.setattr(server, "score_ids", lambda q, ids, mt: scored_behind.append((q, ids)) or [{"fact_id": i, "strict": -9.0} for i in ids])
    res = post({"query": "再检查一遍", "cut": -0.10, "before": "last reply", "ids": [7], "min_trust": 0.3})
    assert res["status"] == 200 and res["score"] == -0.6875 and res["facts"] == [{"fact_id": 7, "strict": -9.0}]
    assert scored_behind == [("last reply\n再检查一遍", [7])]

    monkeypatch.setattr(server.standalone, "score", lambda *a: 0.5)
    res2 = post({"query": "staging deployment config", "cut": -0.10, "before": "last reply", "ids": [7]})
    assert res2["status"] == 200 and res2["score"] == 0.5 and "facts" not in res2 and len(scored_behind) == 1

    assert post({"query": "q", "cut": -0.10, "ids": list(range(33))})["status"] == 400
    server.STATE["device"] = "cpu"
    assert post({"query": "q", "cut": -0.10})["status"] == 404


def test_standalone_doubted_without_before_revokes_weak_negative_hits_and_keeps_standalone(judged, monkeypatch):  # noqa: F811
    umbrella, telescope, meeting = judged.memory.ids
    weak = {"fact_id": telescope, "cos": .55, "rank": 0, "strict": -3.0625}
    borderline = {"fact_id": telescope, "cos": .55, "rank": 0, "strict": -0.35}
    sure = {"fact_id": meeting, "cos": .52, "rank": 1, "strict": 4.5}
    calls, reply_sa = [], {"score": -0.6875}
    base = judged.provider.transport

    def transport(route, body, timeout):
        if route == "/health":
            return {**base(route, body, timeout), "standalone": True}
        if route == "/standalone":
            calls.append((body, timeout))
            if "fails" in reply_sa:
                raise reply_sa["fails"]
            return dict(reply_sa)
        return base(route, body, timeout)

    judged.provider.transport, judged.provider._two_hop = transport, False
    judged.provider._retriever.names_fit = lambda text, f: True
    ask = lambda msg, sess, source="person": judged.memory.recall(msg, agent="t", session_id=sess, source=source, before="")["fact_ids"]

    # Generic prompt with weak negative hit -> revoked, while sure hit survives
    judged.facts = [weak, sure]
    assert ask("再检查一遍", "s1") == [meeting] and len(calls) == 1 and "before" not in calls[0][0]
    # Standalone prompt (score >= cut) -> weak hit kept
    reply_sa["score"] = 0.25
    assert ask("再检查一遍部署脚本", "s2") == [meeting, telescope] and len(calls) == 2
    # Borderline near-zero hit (>= ALONE_STRICT) without before -> /standalone skipped, kept
    judged.facts = [borderline]
    reply_sa["score"] = -0.6875
    assert ask("现在就重启吧", "s3") == [telescope] and len(calls) == 2
    # Explicit search -> /standalone never called
    judged.facts = [weak]
    assert ask("再检查一遍", "s4", source="explicit") == [telescope] and len(calls) == 2
    # Malformed score (bool / nan) or timeout -> fail-safe keeps recall and backs off
    reply_sa["score"] = False
    assert ask("再检查一遍", "s5") == [telescope] and len(calls) == 3
    reply_sa["fails"] = TimeoutError()
    assert ask("再检查一遍", "s6") == ask("再检查一遍", "s7") == [telescope] and len(calls) == 4


def test_standalone_doubted_with_before_handles_low_near_and_preserves_after_and_two_hop(judged, monkeypatch):  # noqa: F811
    umbrella, telescope, meeting = judged.memory.ids
    weak = {"fact_id": telescope, "cos": .55, "rank": 0, "strict": -3.0}
    calls, sa_resp = [], {"score": -0.6875, "facts": [{"fact_id": telescope, "strict": -9.5}]}
    base = judged.provider.transport

    def transport(route, body, timeout):
        if route == "/health":
            return {**base(route, body, timeout), "standalone": True}
        if route == "/standalone":
            calls.append(body)
            return dict(sa_resp)
        if body and body.get("scores_only"):
            return {"facts": [{"fact_id": i, "strict": -1.0} for i in body["ids"]]}
        return base(route, body, timeout)

    judged.provider.transport = transport
    judged.provider._retriever.names_fit = lambda text, f: True
    monkeypatch.setattr(judged.provider, "_two_hop_expand", lambda q, k, t, shown, *a: [umbrella] if shown == [telescope] else [])
    judged.provider._two_hop = True

    # near < 0.55: said_before.doubted skips, standalone checks behind reply and revokes weak + its 2-hop child, keeping 'after'
    judged.facts, judged.more, judged.after = [weak], {"near": 0.48}, [{"fact_id": meeting, "rank": 0, "strict": 6.0}]
    got = judged.ask("再检查一遍", before=REPLY)
    assert got["fact_ids"] == [meeting] and len(calls) == 1 and calls[0]["before"] == said_before.kept(REPLY) and calls[0]["ids"] == [telescope]

    # When behind-reply strict >= LOW (-4.0), weak hit and its 2-hop child are upheld
    sa_resp["facts"] = [{"fact_id": telescope, "strict": -2.5}]
    judged.after = []
    got2 = judged.memory.recall("再检查一遍", agent="t", session_id="upheld", source="person", before=REPLY)
    assert got2["fact_ids"] == [telescope, umbrella] and len(calls) == 2

    # When near >= 0.55, said_before.doubted already handles it -> /standalone not called
    judged.more = {"near": 0.62}
    got3 = judged.memory.recall("再检查一遍", agent="t", session_id="high-near", source="person", before=REPLY)
    assert got3["fact_ids"] == [telescope, umbrella] and len(calls) == 2


def test_claude_code_stop_and_compact_hooks_forward_to_service(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(codex_hook.client, "find", lambda d: {"url": "http://127.0.0.1:1"})
    monkeypatch.setattr(codex_hook.client, "ensure", lambda d, wait=3.0: {"url": "http://127.0.0.1:1"})
    monkeypatch.setattr(codex_hook.client, "call", lambda svc, m, path, body, agent="", timeout=2.0: (
        calls.append((path, body, agent)) or (200, {"context": "<memory-context>restored</memory-context>"})))

    assert codex_hook.answer({"hook_event_name": "Stop", "session_id": "c1", "last_assistant_message": "done"}, tmp_path, "claude-code") == {}
    assert codex_hook.answer({"hook_event_name": "Stop", "session_id": "c1", "agent_id": "sub", "last_assistant_message": "sub"}, tmp_path, "claude-code") == {}
    res = codex_hook.answer({"hook_event_name": "SessionStart", "source": "compact", "session_id": "c1"}, tmp_path, "claude-code")
    assert res == {"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": "<memory-context>restored</memory-context>"}}
    assert codex_hook.answer({"hook_event_name": "SessionStart", "source": "startup", "session_id": "c1"}, tmp_path, "claude-code") == {}
    assert calls == [("/v1/replied", {"session_id": "c1", "reply": "done"}, "claude-code"),
                     ("/v1/compacted", {"session_id": "c1"}, "claude-code")]
