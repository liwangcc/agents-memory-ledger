"""The one-pass reader against Transformers' own forward, one pair at a time and unpadded, on a small random model."""
import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
qwen = pytest.importorskip("transformers.models.qwen3_5")
SEMANTIC = Path(__file__).resolve().parents[2] / "src" / "agents_memory_ledger" / "engine" / "semantic"


@pytest.fixture(scope="module")
def reader():
    spec = importlib.util.spec_from_file_location("am_test_one_pass", SEMANTIC / "one_pass.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    config = qwen.Qwen3_5TextConfig(
        vocab_size=60, hidden_size=48, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, linear_num_key_heads=3, linear_num_value_heads=3, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_conv_kernel_dim=4, layer_types=["linear_attention"] * 3 + ["full_attention"],
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5,
                         "mrope_section": [2, 1, 1], "mrope_interleaved": True})
    return qwen.Qwen3_5ForCausalLM(config).eval()


def alone(model, texts):
    with torch.inference_mode():
        return torch.stack([model(input_ids=torch.tensor([t]), use_cache=False).logits[0, -1] for t in texts])


def texts(opening, *lengths):
    tokens = torch.Generator().manual_seed(len(lengths) + opening)
    start = torch.randint(1, 60, (opening,), generator=tokens).tolist()
    return [start + [1 + n % 59] + torch.randint(1, 60, (length - 1,), generator=tokens).tolist()
            for n, length in enumerate(lengths)]


@pytest.mark.parametrize("given", [
    texts(90, 40, 7, 64, 65, 1, 130, 12), texts(2, 5, 3), texts(1, 1, 1, 2), texts(200, 31),
    [[5, 6, 7, 8]] * 3,  # the same pair again: each still has a token of its own
])
def test_every_pair_reads_as_it_does_alone(reader, model, given):
    assert torch.allclose(reader.logits(model, given), alone(model, given), atol=2e-4)


def test_more_tokens_than_a_pass_holds_are_read_in_several(reader, model, monkeypatch):
    given = texts(30, 50, 20, 45, 9, 70, 33)
    monkeypatch.setattr(reader, "TOKENS", 110)
    passes = []
    read = reader._read
    monkeypatch.setattr(reader, "_read", lambda m, opening, rows: passes.append(len(rows)) or read(m, opening, rows))
    assert torch.allclose(reader.logits(model, given), alone(model, given), atol=2e-4)
    assert len(passes) > 1 and sum(passes) == len(given)
    monkeypatch.setattr(reader, "TOKENS", 10)  # shorter than one pair: read all the same, one at a time
    assert torch.allclose(reader.logits(model, given), alone(model, given), atol=2e-4)
