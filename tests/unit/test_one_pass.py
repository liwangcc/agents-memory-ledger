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


@pytest.fixture(scope="module", params=[3, 6], ids=["as many value heads as key heads", "twice as many, as in the 4B"])
def model(request):
    torch.manual_seed(0)
    config = qwen.Qwen3_5TextConfig(
        vocab_size=60, hidden_size=48, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, linear_num_key_heads=3, linear_num_value_heads=request.param, linear_key_head_dim=8,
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


@pytest.mark.parametrize("groups", [
    [texts(90, 40, 7, 64), texts(20, 12, 130), texts(140, 5, 5, 9)],  # openings of three lengths, not in order
    [texts(65, 3), texts(64, 70), texts(63, 1, 2)], [texts(1, 1), texts(200, 31, 64, 65)],
    [texts(33, 20, 21), texts(33, 20, 21)],  # the same group twice
])
def test_groups_with_openings_of_their_own_are_read_beside_each_other(reader, model, groups, monkeypatch):
    flat = [text for group in groups for text in group]
    passes = []
    read = reader._read
    monkeypatch.setattr(reader, "_read", lambda m, openings, rows: passes.append(len(openings)) or read(m, openings, rows))
    assert torch.allclose(reader.logits(model, groups), alone(model, flat), atol=2e-4)
    assert passes == [len(groups)]
    for room in (150, 60, 10):  # a group goes on in the next pass, its opening again
        monkeypatch.setattr(reader, "TOKENS", room)
        assert torch.allclose(reader.logits(model, groups), alone(model, flat), atol=2e-4)
    assert len(passes) > 6


@pytest.mark.parametrize("opening", [90, 64, 2, 1])
def test_what_every_pair_starts_with_is_read_once_for_all_requests(reader, model, opening, monkeypatch):
    head = texts(opening, 1)[0][:opening]
    asked = [[head + text for text in texts(own, *lengths)] for own, lengths in ((40, (7, 64, 1)), (3, (12, 70)), (1, (5, 5)))]
    flat = [text for group in asked for text in group]
    passes = []
    read = reader._read
    monkeypatch.setattr(reader, "_read", lambda m, openings, *rest: passes.append(sum(map(len, openings))) or read(m, openings, *rest))
    reader.keep(model, head)
    try:
        for groups in (asked, asked[0], asked):
            given = flat if groups is asked else groups
            assert torch.allclose(reader.logits(model, groups), alone(model, given), atol=2e-4)
        assert passes == [opening, 44, 40, 44]  # the kept tokens once, then what the openings have of their own
        with monkeypatch.context() as small:
            small.setattr(reader, "TOKENS", 60)
            assert torch.allclose(reader.logits(model, asked), alone(model, flat), atol=2e-4)
        others = [texts(50, 9, 20), [head + [1, 2], head + [3]]]  # one starts otherwise, one is no more than the kept tokens
        for groups in others:
            assert torch.allclose(reader.logits(model, groups), alone(model, groups), atol=2e-4)
        assert passes[-2:] == [50, opening]
    finally:
        del model.recall_opening, model.recall_left


@pytest.fixture
def passes(reader, model, monkeypatch):
    """What each pass read: (the tokens of its openings, its pairs)."""
    passes, read = [], reader._read
    monkeypatch.setattr(reader, "_read", lambda m, openings, rows, *rest: passes.append((sum(map(len, openings)), len(rows))) or read(m, openings, rows, *rest))
    yield passes
    for name in {"recall_question", "recall_opening", "recall_left"} & vars(model).keys():
        delattr(model, name)


@pytest.mark.parametrize("head", [0, 20, 1])
def test_a_long_question_is_read_once_for_all_the_passes_of_the_requests_that_have_it(reader, model, head, monkeypatch, passes):
    """A message of thousands of characters before forty facts, and then before eight of them: each pass would read all of it again."""
    given, other, short = texts(100, 30, 7, 64, 65, 1, 12), texts(90, 40, 9, 60), texts(25, 60, 60)
    monkeypatch.setattr(reader, "TOKENS", 120), monkeypatch.setattr(reader, "QUESTION", 40)

    def read(some):
        passes.clear()
        assert torch.allclose(reader.logits(model, some), alone(model, some), atol=2e-4)
        return list(passes)

    if head:
        reader.keep(model, given[0][:head])
        reader._kept(model)
    again = read(given)
    assert again == [(100 - head, n) for _, n in again] and len(again) > 3  # the 2B's are never read together
    with reader.together(model):
        first, *rest = read(given)
        assert first == (99 - head, 1) and {opening for opening, _ in rest} == {1} and sum(n for _, n in rest) == 6
        few = read(given[2:4])
        assert sum(n for _, n in few) == 2 and {opening for opening, _ in few} == {1}  # the next request with it reads none of it
        assert read(other)[0] == (89 - (head if other[0][:head] == given[0][:head] else 0), 1)  # another question: all of its own
        groups = [given, short]
        assert torch.allclose(reader.logits(model, groups), alone(model, [*given, *short]), atol=2e-4)
    assert not hasattr(model, "recall_question") and read(given) == again  # held for that message alone
    with reader.together(model):
        assert all(opening >= 25 - head for opening, _ in read(short))  # soon read
        monkeypatch.setattr(reader, "TOKENS", 400)
        assert read(given) == [(100 - head, 6)]  # one pass holds all
        monkeypatch.setattr(reader, "TOKENS", 50)  # shorter than the question
        assert read(given)[0] == (99 - head, 1)
    with pytest.raises(ZeroDivisionError), reader.together(model):
        1 / 0
    assert not hasattr(model, "recall_question")


def test_rows_behind_a_long_question_take_turns_to_look_back(reader, model, monkeypatch, passes):
    """Each has a copy of what lies before it: of a few at a time there is room for."""
    given, seen, attend = texts(100, 30, 7, 64, 65, 1, 12), [], reader.F.scaled_dot_product_attention
    monkeypatch.setattr(reader, "TOKENS", 260), monkeypatch.setattr(reader, "QUESTION", 40), monkeypatch.setattr(reader, "_COPIED", 210)
    monkeypatch.setattr(reader.F, "scaled_dot_product_attention", lambda q, *a, **k: seen.append(len(q)) or attend(q, *a, **k))
    with reader.together(model):
        read = reader.logits(model, given)
        rows = [n for _, n in passes[1:]]
        assert max(rows) > 2 and max(seen) == 2 and sum(seen) == 2 + 6 + len(rows)  # the question, its last token, and each opening
    seen.clear()
    assert torch.allclose(read, alone(model, given), atol=2e-4)


def test_a_search_without_the_adapter_starts_from_a_reading_without_it(reader, model):
    given = texts(30, 5, 9)
    reader.keep(model, given[0][:20])
    model.recall_projections = [torch.nn.Module()]
    try:
        for enabled in (True, False, True):
            model.recall_projections[0].enabled = enabled
            assert torch.allclose(reader.logits(model, given), alone(model, given), atol=2e-4)
        assert set(model.recall_left) == {True, False}
    finally:
        del model.recall_opening, model.recall_left, model.recall_projections
