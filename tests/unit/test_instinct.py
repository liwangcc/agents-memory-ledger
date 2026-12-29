"""The optional CUDA judge. CPU doubles exercise the wiring without downloading a model."""
import hashlib
import importlib.util
import os
import sys
from functools import partial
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


def test_an_adapters_readings_are_put_on_the_scale_the_limits_were_measured_on(server, monkeypatch):
    """By its own knots, in one pass or in batches; what the base alone reads stays as it is."""
    torch = pytest.importorskip("torch")
    scale = partial(module("instinct").on_scale, ((-4.0, -5.0), (0.0, -2.0), (4.0, 4.0)))
    assert scale([-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 7.5]) == [-7.0, -5.0, -3.5, -2.0, 1.0, 4.0, 7.5]
    read = torch.tensor([[1.0, 3.0], [2.0, 0.0]])
    projection = SimpleNamespace(enabled=True)
    server.STATE.update(judge=(lambda texts, **_: {"input_ids": texts}, SimpleNamespace(recall_projections=(projection,)), 1, 0, "cuda"), scale=scale)
    monkeypatch.setattr(server, "_last_logits", lambda model, enc, dev, window: read)
    for reader in (SimpleNamespace(logits=lambda model, texts: read), None):
        server.STATE["one_pass"], projection.enabled = reader, True
        assert server._judge_whole(["one", "two"]) == [1.0, -3.5]
        projection.enabled = False
        assert server._judge_whole(["one", "two"]) == [2.0, -2.0]


def test_the_scale_is_the_loaded_adapters_and_goes_with_it(server, monkeypatch, tmp_path):
    """The way from the file to its knots. No torch needed: the judge itself is a double."""
    adapter = tmp_path / "recall.safetensors"
    adapter.write_bytes(b"trained on")
    known = {hashlib.sha256(b"trained on").hexdigest(): "its knots"}
    fake = SimpleNamespace(BATCH={"instinct-2b-int8": 4}, SCALE=known, on_scale=lambda knots, values: (knots, values),
                           judge=lambda *_: (None, SimpleNamespace(), 1, 0, "cuda"))
    for name, double in (("instinct", fake), ("one_pass", SimpleNamespace(keep=lambda *_: None)), ("torch", SimpleNamespace())):
        monkeypatch.setitem(sys.modules, name, double)
    for name, value in (("JUDGE_ADAPTER", str(adapter)), ("_instruction", list), ("_check_one_pass", lambda: None)):
        monkeypatch.setattr(server, name, value)
    server.load_judge()
    assert server.STATE["judge"] and server.STATE["scale"]([1.0]) == ("its knots", [1.0])
    known.clear()
    server.load_judge()
    assert server.STATE["judge"] and server.STATE["scale"] is None


def test_an_adapter_with_a_scale_is_listed_wherever_the_shipped_one_is():
    """One table left out would silently turn a check off, or fall back to another judge's limit. No torch needed."""
    import ast
    import importlib
    import pkgutil

    from agents_memory_ledger.engine import semantic
    from agents_memory_ledger.engine.semantic import judged_recall, pieces, said_before

    shipped, limits = ("instinct-2b-int8", judged_recall._INSTINCT_E2), {}
    for found in pkgutil.iter_modules(semantic.__path__):
        if found.name == "managed_server":  # a script: it holds no limit, and reads its settings as it is imported
            continue
        try:
            loaded = importlib.import_module(f"{semantic.__name__}.{found.name}")
        except ImportError:  # the model runtime's own
            continue
        limits.update({(found.name, name): value for name, value in vars(loaded).items() if isinstance(value, dict) and shipped in value})
    assert {name for name, _ in limits} >= {"judged_recall", "pieces", "said_before", "acting", "standalone"}
    source = (SEMANTIC / "instinct.py").read_text(encoding="utf-8")
    tables = {node.targets[0].id: ast.literal_eval(node.value) for node in ast.parse(source).body
              if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in ("SCALE", "_ADAPTERS")}
    for adapter, knots in tables["SCALE"].items():
        assert adapter in tables["_ADAPTERS"]
        assert all(a < c and b < d for (a, b), (c, d) in zip(knots, knots[1:]))  # rising: no two readings change places
        for table in (*limits.values(), pieces.TWO, said_before.AGAIN):
            assert ("instinct-2b-int8", adapter) in table
    # A judge with limits of its own for longer messages has them wherever a message is held to one; what the agent does is no message.
    asked = [table for (file, _), table in limits.items() if file != "acting"] + [pieces.TWO, said_before.AGAIN]
    longer = {judge for table in asked for judge in table if judge[1].endswith(judged_recall.LONGER)}
    assert all(judge in table for judge in longer for table in asked)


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
    ("adapter-24l-mlp-e2.safetensors", 24, "993dabe341f1afb4a11065269626eae4c9a550105da0136138b589a8f87068a4"),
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
