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
    }
    filename = tmp_path / config.FILE
    filename.write_text(config.changed(config.load(tmp_path, {}), {**settings, **overrides}), encoding="utf-8")
    return config.load(tmp_path, {})


@pytest.mark.parametrize("key,value", [
    ("models.reranker.profile", "int4"), ("models.reranker.profile", "standard"),
    ("models.reranker.model", ""), ("models.reranker.adapter", ""),
])
def test_refuse_ambiguous_profiles(tmp_path, key, value):
    with pytest.raises(config.ConfigError):
        configured(tmp_path, **{key: value})


@pytest.mark.parametrize("profile", ("instinct-2b-bf16", "instinct-2b-int8"))
def test_sidecar_receives_only_the_requested_models(tmp_path, monkeypatch, profile):
    settings = configured(tmp_path, **{"models.reranker.profile": profile})
    monkeypatch.setenv("SEMANTIC_JUDGE_PROFILE", "wrong")
    monkeypatch.setattr(sidecar, "health", lambda *a, **kw: None)
    monkeypatch.setattr(sidecar.subprocess, "Popen", lambda *a, **kw: SimpleNamespace(pid=1, env=kw["env"]))
    env = sidecar.start(settings).env
    assert env["SEMANTIC_JUDGE_PROFILE"] == profile
    assert env["SEMANTIC_JUDGE_MODEL"] == str(tmp_path / "large")
    assert env["SEMANTIC_JUDGE_ADAPTER"] == str(tmp_path / "recall.safetensors")
    settings.values["models"]["reranker"]["enabled"] = False
    assert not any(k.startswith("SEMANTIC_JUDGE_") for k in sidecar.start(settings).env)


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("SEMANTIC_DB", str(tmp_path / "store.db"))
    monkeypatch.setenv("SEMANTIC_STORE_ID", "test")
    monkeypatch.setenv("SEMANTIC_JUDGE_PROFILE", "instinct-2b-int8")
    monkeypatch.setenv("SEMANTIC_DEVICE", "cuda")
    monkeypatch.setenv("SEMANTIC_JUDGE_MODEL", "large")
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


def test_a_pair_left_alone_in_its_batch_is_read_without_its_padding(server):
    """Transformers 5.8 masks no padding in a batch of one: the last of 45 pairs read -6.25 for -8.42."""
    torch = pytest.importorskip("torch")
    given = []

    def forward(input_ids, attention_mask, use_cache, logits_to_keep):
        given.append((input_ids.tolist(), attention_mask.tolist()))
        return SimpleNamespace(logits=input_ids[:, -1:, None])

    ids = torch.tensor([[0, 5, 6], [7, 8, 9], [0, 0, 4]])  # padded on the left
    server._last_logits(forward, dict(input_ids=ids, attention_mask=(ids > 0).long()), "cpu", 2)
    assert given == [([[0, 5, 6], [7, 8, 9]], [[0, 1, 1], [1, 1, 1]]), ([[4]], [[1]])]


@pytest.mark.parametrize("apart,kept", [(0.1, True), (3.0, False)])
def test_the_one_pass_reader_stays_only_while_it_reads_as_the_library_does(server, monkeypatch, apart, kept):
    torch = pytest.importorskip("torch")
    quick = SimpleNamespace(logits=lambda model, texts: torch.tensor([[0.0, 1.0 + apart]] * len(texts)))
    tokenizer = lambda texts, **_: {"input_ids": torch.zeros(len(texts), 1), "attention_mask": torch.ones(len(texts), 1)}  # noqa: E731
    server.STATE.update(judge=(tokenizer, None, 1, 0, "cuda"), one_pass=quick)
    monkeypatch.setattr(server, "_last_logits", lambda model, enc, dev, window: torch.tensor([[0.0, 1.0]]))
    server._check_one_pass()
    assert (server.STATE["one_pass"] is quick) == kept


def test_a_failed_pass_is_read_in_batches_then_and_later(server, monkeypatch):
    torch = pytest.importorskip("torch")

    def broken(model, texts):
        raise RuntimeError("out of memory")

    tokenizer = lambda texts, **_: {"input_ids": texts}  # noqa: E731
    server.STATE.update(judge=(tokenizer, None, 1, 0, "cuda"), one_pass=SimpleNamespace(logits=broken))
    monkeypatch.setattr(server, "_last_logits", lambda model, enc, dev, window: torch.tensor([[1.0, 3.0]] * 2))
    assert server._judge_whole(["one", "two"]) == [2.0, 2.0]
    assert server.STATE["one_pass"] is None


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
    monkeypatch.setattr(m, "_ADAPTERS", {m._sha(wrong): 24})
    (tmp_path / "model.safetensors").touch()
    with pytest.raises(ValueError, match="Ambiguous"):
        m._validate(tmp_path, wrong)


@pytest.mark.parametrize("filename,depth,expected", [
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
