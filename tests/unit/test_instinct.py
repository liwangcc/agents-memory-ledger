"""The optional CUDA judge. CPU doubles exercise the wiring without downloading a model."""
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents_memory_ledger import config, sidecar

SEMANTIC = Path(config.__file__).parent / "engine" / "semantic"


def module(name):
    spec = importlib.util.spec_from_file_location("test_" + name, SEMANTIC / (name + ".py"))
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def configured(tmp_path, **overrides):
    settings = {
        "models.embedding.mode": "local", "models.embedding.command": ["python", "{server}"],
        "models.reranker.enabled": True, "models.reranker.profile": "instinct-2b-int8",
        "models.reranker.model": "large", "models.reranker.adapter": "recall.safetensors",
        "models.reminder.enabled": True, "models.reminder.model": "small", "models.reminder.adapter": "keep",
    }
    filename = tmp_path / config.FILE
    filename.write_text(config.changed(config.load(tmp_path, {}), {**settings, **overrides}), encoding="utf-8")
    return config.load(tmp_path, {})


@pytest.mark.parametrize("key,value", [
    ("models.reranker.profile", "int4"), ("models.reranker.model", ""),
    ("models.reranker.adapter", ""), ("models.reminder.model", ""),
])
def test_refuse_ambiguous_profiles(tmp_path, key, value):
    with pytest.raises(config.ConfigError):
        configured(tmp_path, **{key: value})


@pytest.mark.parametrize("profile", ("instinct-2b-bf16", "instinct-2b-int8", "standard"))
def test_sidecar_receives_only_the_requested_models(tmp_path, monkeypatch, profile):
    settings = configured(tmp_path, **{"models.reranker.profile": profile})
    monkeypatch.setenv("SEMANTIC_KEEP_MODEL", "wrong")
    monkeypatch.setenv("SEMANTIC_JUDGE_PROFILE", "wrong")
    monkeypatch.setattr(sidecar, "health", lambda *a, **kw: None)
    monkeypatch.setattr(sidecar.subprocess, "Popen", lambda *a, **kw: SimpleNamespace(pid=1, env=kw["env"]))
    env = sidecar.start(settings).env
    assert env["SEMANTIC_JUDGE_PROFILE"] == profile
    assert env["SEMANTIC_JUDGE_MODEL"] == str(tmp_path / "large")
    assert env["SEMANTIC_JUDGE_ADAPTER"] == str(tmp_path / "recall.safetensors")
    assert env["SEMANTIC_KEEP_ADAPTER"] == str(tmp_path / "keep")
    assert env.get("SEMANTIC_KEEP_MODEL") == (None if profile == "standard" else str(tmp_path / "small"))
    settings.values["models"]["reranker"]["enabled"] = False
    assert not any(k.startswith(("SEMANTIC_KEEP_", "SEMANTIC_JUDGE_")) for k in sidecar.start(settings).env)


def test_no_reminder_required_for_judge_only(tmp_path):
    assert not configured(tmp_path, **{"models.reminder.model": "", "models.reminder.adapter": ""}).warnings


def test_disabled_reminder_ignores_saved_paths_and_inherited_environment(tmp_path, monkeypatch):
    settings = configured(tmp_path, **{"models.reminder.enabled": False, "models.reminder.model": ""})
    assert not settings.warnings and not settings.reminder_adapter
    monkeypatch.setenv("SEMANTIC_KEEP_MODEL", "stale")
    monkeypatch.setenv("SEMANTIC_KEEP_ADAPTER", "stale")
    monkeypatch.setattr(sidecar, "health", lambda *a, **kw: None)
    monkeypatch.setattr(sidecar.subprocess, "Popen", lambda *a, **kw: SimpleNamespace(pid=1, env=kw["env"]))
    env = sidecar.start(settings).env
    assert env["SEMANTIC_JUDGE_PROFILE"] == "instinct-2b-int8"
    assert "SEMANTIC_KEEP_MODEL" not in env and "SEMANTIC_KEEP_ADAPTER" not in env


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("SEMANTIC_DB", str(tmp_path / "store.db"))
    monkeypatch.setenv("SEMANTIC_STORE_ID", "test")
    monkeypatch.setenv("SEMANTIC_JUDGE_PROFILE", "instinct-2b-int8")
    monkeypatch.setenv("SEMANTIC_DEVICE", "cuda")
    monkeypatch.setenv("SEMANTIC_JUDGE_MODEL", "large")
    monkeypatch.setenv("SEMANTIC_KEEP_ADAPTER", "keep")
    return module("managed_server")


def test_microbatches_keep_order_and_padding(server):
    torch = pytest.importorskip("torch")
    server.STATE["window"] = 4
    batches = []

    def forward(input_ids, attention_mask, use_cache, logits_to_keep):
        assert not use_cache and logits_to_keep == 1
        assert input_ids.shape == attention_mask.shape
        batches.append(input_ids.shape)
        return SimpleNamespace(logits=input_ids[:, -1:, None])

    for width, expected in [(128, [4, 4, 1]), (1024, [2, 2, 2, 2, 1]), (2304, [1] * 9)]:
        batches.clear()
        ids = torch.arange(9 * width).view(9, width)
        got = server._last_logits(forward, dict(input_ids=ids, attention_mask=torch.ones_like(ids)), "cpu", 4)
        assert torch.equal(got[:, 0], ids[:, -1])
        assert batches == [(n, width) for n in expected]


def test_separate_reminder_failure_keeps_the_judge(server, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import instinct

    judge = object()
    monkeypatch.setattr(instinct, "judge", lambda *args: judge)
    monkeypatch.setattr(server, "judge_scores", lambda *args: None)

    def broken(*args):
        raise ValueError("incompatible base")

    monkeypatch.setattr(instinct, "reminder", broken)
    server.load_judge()
    assert server.STATE["judge"] is judge and not server.STATE["keep"] and server.STATE["reminder"] is None
    monkeypatch.setattr(instinct, "judge", broken)
    server.load_judge()
    assert server.STATE["judge"] is None and not server.STATE["keep"]


def test_separate_reminder_does_not_use_the_judge(server):
    torch = pytest.importorskip("torch")

    class Tokenizer:
        def __call__(self, texts, **kwargs):
            return {"input_ids": [[1] for _ in texts]}

        def encode(self, *args, **kwargs):
            return [1]

        def pad(self, rows, **kwargs):
            return {"input_ids": torch.tensor(rows["input_ids"])}

    def model(input_ids, **kwargs):
        return SimpleNamespace(logits=torch.tensor([[[0., 1.]]]).repeat(len(input_ids), 1, 1))

    server.STATE.update(judge=object(), reminder=(Tokenizer(), model, 1, 0, "cpu"), window=4)
    assert server.keep_scores(["test"] * 9, "keep") == pytest.approx([0.7310586] * 9)


def test_int8_keeps_per_channel_scales_and_unquantized_lora():
    torch = pytest.importorskip("torch")
    m = module("instinct")
    layer = torch.nn.Linear(3, 3, bias=False, dtype=torch.bfloat16)
    layer.weight.data.copy_(torch.tensor([[0., 0., 0.], [-1., .3, .2], [2., -.4, .6]]))
    base = m.Int8Linear(layer)
    assert base.packed.dtype == torch.int8 and base.scales.shape == (3,)
    assert (base.scales > 0).all()
    x = torch.eye(3, dtype=torch.bfloat16)
    assert torch.allclose(base(x), layer(x), atol=.01)
    a, b = torch.ones(1, 3), torch.ones(3, 1)
    assert torch.equal(m.Adapted(base, a, b)(x), base(x) + 1)
    emb = torch.nn.Embedding(5, 3, padding_idx=2)
    ids = torch.tensor([[0, 3, 2]])
    assert torch.equal(m.HostLookup(emb)(ids), emb(ids))


def test_refuse_wrong_lora_and_shadow_checkpoint(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    m = module("instinct")
    wrong = tmp_path / "other.safetensors"
    wrong.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="adapter"):
        m._validate(tmp_path, wrong)
    monkeypatch.setattr(m, "_ADAPTERS", {m._sha(wrong): 4})
    (tmp_path / "model.safetensors").touch()
    with pytest.raises(ValueError, match="Ambiguous"):
        m._validate(tmp_path, wrong)


@pytest.mark.parametrize("filename,depth,expected", [
    ("adapter.safetensors", 4, "6361115acd4a3f687d7158697afdea4ff852384edccabf0d5e998d6b7597893d"),
    ("adapter-24l-e2.safetensors", 24, "3947ae4f25ac403316082b3ba9521a5969d6bf2954dc83f7c2701550b91b2fa2"),
])
def test_bundled_candidate_is_pinned(filename, depth, expected):
    import hashlib

    path = Path(__file__).resolve().parents[2] / "models" / "instinct-2b" / filename
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == expected
    assert f'"{digest}": {depth}' in (SEMANTIC / "instinct.py").read_text(encoding="utf-8")


def test_index_limits_long_rows_only_on_instinct(server):
    assert server._encode_batch(["word" * 1000]) == 16
    server.STATE["window"] = 4
    assert server._encode_batch(["short", "通常的消息"]) == 16
    assert server._encode_batch(["short", "word" * 1000]) == 2
    assert server._encode_batch(["文" * 5000]) == 1
