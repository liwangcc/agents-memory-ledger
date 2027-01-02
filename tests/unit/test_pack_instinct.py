"""The 4B in one file: made by training/pack_instinct.py, loaded by engine/semantic/instinct.py. On a small model of the same kind."""
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
import pack_instinct
from test_instinct import module

OLD, NEW = "a" * 64, "b" * 64
LARGE = {f"model.layers.{n}.{name}" for n, own in enumerate((("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"),
                                                                 ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")))
         for name in ("mlp.up_proj", "mlp.gate_proj", "mlp.down_proj", *own)}
SMALL = {"model.layers.0.linear_attn.in_proj_a", "model.layers.0.linear_attn.in_proj_b"}
MLP = "model.layers.0.mlp.up_proj"


def four_bits(torch, rows, columns):
    """Codes of their own, and the weight they stand for."""
    codes, groups = torch.randint(0, 16, (rows, columns)), (rows, columns // 32, 1)
    scales, starts = (torch.rand(groups) * .1).half(), (torch.rand(groups) - .5).half()
    top, low = codes.chunk(2)
    whole = (starts.float() + codes.view(rows, -1, 32) * scales.float()).flatten(1)
    return dict(packed=(top + 16 * low).to(torch.uint8), scales=scales, starts=starts), whole


@pytest.fixture
def parts(tmp_path, monkeypatch):
    """A base in two files, its large projections in four bits, and the LoRA that is left for the small ones; and the base that those make."""
    torch = pytest.importorskip("torch")
    qwen, files = pytest.importorskip("transformers.models.qwen3_5"), pytest.importorskip("safetensors.torch")
    from transformers import AutoConfig, AutoModelForCausalLM

    torch.manual_seed(3)
    words = dict(vocab_size=128, hidden_size=64, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
                 head_dim=16, layer_types=["linear_attention", "full_attention"], linear_num_key_heads=4, linear_num_value_heads=4,
                 linear_key_head_dim=16, linear_value_head_dim=16, tie_word_embeddings=True)
    base = tmp_path / "base"
    qwen.Qwen3_5Config(text_config=words, tie_word_embeddings=True).save_pretrained(base)
    meant = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(base), dtype=torch.bfloat16).eval()
    meant.load_state_dict({k: torch.randn_like(v) * .1 for k, v in meant.state_dict().items()})
    weights = {k.replace("model.", pack_instinct.WORDS, 1): v.clone() for k, v in meant.state_dict().items() if k != "lm_head.weight"}
    weights = {k: v.float() if k.endswith("A_log") else v for k, v in weights.items()}  # a few are in FP32 there
    names = sorted(weights)
    files.save_file({k: weights[k] for k in names[:9]}, base / "model-1.safetensors")
    files.save_file({**{k: weights[k] for k in names[9:]}, "model.visual.x": torch.ones(2)}, base / "model-2.safetensors")
    lora, four = {}, {}
    for name in sorted(LARGE | SMALL):
        layer, some = meant.get_submodule(name), .1 * (name in SMALL)
        lora[f"{name}.a"], lora[f"{name}.b"] = torch.randn(16, layer.in_features).half() * some, torch.randn(layer.out_features, 16).half() * some
        if name in LARGE:
            codes, whole = four_bits(torch, layer.out_features, layer.in_features)
            four.update({f"{name}.{k}": v for k, v in codes.items()})
            layer.weight.data = whole.bfloat16()
            continue
        delta = lora[f"{name}.b"].bfloat16() @ lora[f"{name}.a"].bfloat16()
        layer.register_forward_hook(lambda _m, x, y, delta=delta: y + torch.nn.functional.linear(x[0], delta))
    files.save_file(lora, tmp_path / "lora.safetensors")
    files.save_file(four, tmp_path / "four.safetensors", metadata={"lora": pack_instinct.sha(tmp_path / "lora.safetensors")})
    for name in ("tokenizer.json", "tokenizer_config.json", "LICENSE"):
        (base / name).write_text(name)
    monkeypatch.setattr(pack_instinct, "LARGE", 64)
    monkeypatch.setattr(pack_instinct, "BASE", {p.name: pack_instinct.sha(p) for p in base.iterdir() if p.name != "LICENSE"})
    return base, tmp_path / "lora.safetensors", tmp_path / "four.safetensors", meant


def test_the_packed_file_loads_as_the_base_with_its_four_bits_and_its_lora(parts, tmp_path, monkeypatch, capsys):
    import torch
    import transformers
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    base, lora, four, meant = parts
    pack_instinct.pack(base, lora, four, tmp_path / "out")
    pack_instinct.pack(base, lora, four, tmp_path / "again")
    digest = pack_instinct.sha(tmp_path / "out/model.safetensors")
    assert digest == pack_instinct.sha(tmp_path / "again/model.safetensors") and capsys.readouterr().out.rstrip().endswith(f"pin {digest}")
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda path, **_: "a tokenizer")
    m = module("instinct")
    model, tokenizer = m._load_packed(tmp_path / "out")
    assert tokenizer == "a tokenizer" and {n for n, x in model.named_modules() if isinstance(x, m.Int4Linear)} == LARGE
    assert {n for n, x in model.named_modules() if isinstance(x, m.Adapted)} == SMALL
    for name, tensor in [*meant.named_parameters(), *meant.named_buffers()]:
        ours = dict([*model.named_parameters(), *model.named_buffers()])
        if name.removesuffix(".weight") not in LARGE | SMALL:
            assert ours[name].dtype == tensor.dtype and torch.equal(ours[name], tensor), name
    assert model.lm_head.weight is model.model.embed_tokens.weight
    ids = torch.randint(0, 128, (2, 9))
    with torch.inference_mode():
        ours, theirs = (x(input_ids=ids, use_cache=False).logits.float() for x in (model, meant))
    assert torch.allclose(ours, theirs, atol=.05 * theirs.std().item())
    with safe_open(tmp_path / "out/model.safetensors", "pt") as file:
        made = json.loads(file.metadata()["made_of"])
        assert made == {"base": made["base"], "lora": pack_instinct.sha(lora), "four_bits": pack_instinct.sha(four), "merged": True}
        assert {k.rpartition(".")[0] for k in file.keys() if k.endswith((".a", ".b"))} == SMALL  # the zeros stay behind
    held = load_file(tmp_path / "out/model.safetensors")
    wrong = {"short": {k: v for k, v in held.items() if k != "model.norm.weight"}, "long": {**held, "model.more.weight": torch.ones(1)}}
    for name, weights in wrong.items():
        (tmp_path / name).mkdir()
        shutil.copyfile(base / "config.json", tmp_path / name / "config.json")
        save_file(weights, tmp_path / name / "model.safetensors")
        with pytest.raises(ValueError, match="Unexpected or missing"):
            m._load_packed(tmp_path / name)


def test_its_lora_cannot_be_switched_off_and_its_opening_is_read_once(parts, tmp_path, monkeypatch):
    """A search that reads without the adapter, where there is one to switch, reads the 4B as ever."""
    import torch
    import transformers
    from agents_memory_ledger.engine.semantic import wide_judge

    pack_instinct.pack(*parts[:3], tmp_path / "out")
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda path, **_: "a tokenizer")
    one_pass, model = module("one_pass"), module("instinct")._load_packed(tmp_path / "out")[0]
    texts = [[1, 2, 3, 4, 5, n, 7] for n in range(3)]
    one_pass.keep(model, [1, 2, 3])
    as_ever = one_pass.logits(model, texts)
    wide_judge.switch(model, False)
    assert torch.equal(one_pass.logits(model, texts), as_ever) and len(model.recall_left) == 1
    wide_judge.switch(model, True)
    assert torch.equal(one_pass.logits(model, texts), as_ever) and len(model.recall_left) == 1


def test_what_was_made_for_another_base_is_not_packed(parts, tmp_path):
    import torch
    from safetensors.torch import load_file, save_file

    base, lora, four, _ = parts
    small, bits = f"{min(SMALL)}.b", {k: v.clone() for k, v in load_file(four).items()}
    for path, lost in ((four, f"{MLP}.scales"), (lora, f"{MLP}.a"), (lora, small)):
        held = {k: v.clone() for k, v in load_file(path).items()}
        less = {k: v for k, v in held.items() if k != lost}
        wrongs = [(less, "not this base's"), ({**held, "model.layers.9.more": held[lost].clone()}, "not this base's"),
                  ({**less, lost: held[lost][:-1].clone()}, "not this base's")]
        if path == lora:  # the LoRA is beside what it is in, too; or what is beside is lost
            wrongs.append(({**less, lost: torch.ones_like(held[lost]) * (lost != small)}, "has to be 0 where"))
        for wrong, why in wrongs:
            save_file(wrong, tmp_path / "wrong.safetensors", metadata={"lora": pack_instinct.sha(lora)} if path == four else None)
            if path == lora:  # as if the four bits were made with it
                save_file(bits, four, metadata={"lora": pack_instinct.sha(tmp_path / "wrong.safetensors")})
            with pytest.raises(ValueError, match=why):
                pack_instinct.pack(base, *((lora, tmp_path / "wrong.safetensors") if path == four else (tmp_path / "wrong.safetensors", four)), tmp_path / "no")
    (base / "tokenizer.json").write_text("another")
    with pytest.raises(ValueError, match="Not the pinned base.*tokenizer.json"):
        pack_instinct.pack(base, lora, four, tmp_path / "no")
    assert not (tmp_path / "no").exists()


def test_four_bits_say_which_lora_they_were_made_with(parts, tmp_path):
    from safetensors.torch import load_file, save_file

    base, lora, four, _ = parts
    bits = {k: v.clone() for k, v in load_file(four).items()}
    for says, why in (({"lora": "0" * 64}, "not what was left"), (None, "do not say"), ({"made": "today"}, "do not say")):
        save_file(bits, four, metadata=says)
        with pytest.raises(ValueError, match=why):
            pack_instinct.pack(base, lora, four, tmp_path / "no")
    assert not (tmp_path / "no").exists()


def test_a_directory_with_another_file_is_refused(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    m = module("instinct")
    monkeypatch.setattr(m.torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(m, "_load_packed", lambda path: ("a model", "a tokenizer"))
    monkeypatch.setattr(m, "_compact", lambda *given: given)
    for name in m._FILES_4B:
        (tmp_path / name).write_text(name)
    with pytest.raises(ValueError, match="Unexpected Instinct 4B file"):
        m.judge("instinct-4b-int4", tmp_path, "")
    for more in ("adapter_config.json", "added_tokens.json", "special_tokens_map.json"):  # Transformers would read them, too
        (tmp_path / more).write_text("{}")
        with pytest.raises(ValueError, match="Ambiguous Instinct 4B directory"):
            m.judge("instinct-4b-int4", tmp_path, "")
        (tmp_path / more).unlink()
    with pytest.raises(ValueError, match="Unexpected Instinct 4B file"):
        m.judge("instinct-4b-int4", tmp_path, "")
    monkeypatch.setattr(m, "_FILES_4B", {name: m._sha(tmp_path / name) for name in m._FILES_4B})
    assert m.judge("instinct-4b-int4", tmp_path, "")[:2] == ("a model", "a tokenizer")


def test_four_bits_are_read_back_as_they_were_written():
    torch = pytest.importorskip("torch")
    m = module("instinct")
    codes, whole = four_bits(torch, 6, 64)
    layer = m.Int4Linear(**codes)
    assert torch.allclose(layer.weight_in(torch.float32), whole, atol=1e-3)  # no row changes places
    x = torch.eye(64, dtype=torch.bfloat16)
    assert torch.equal(layer(x), layer.weight_in(torch.bfloat16).T)
    for wrong in (dict(packed=codes["packed"][:, :33]), dict(packed=codes["packed"].int()), dict(scales=codes["scales"].float()),
                  dict(starts=codes["starts"][:4])):
        with pytest.raises(ValueError):
            m.Int4Linear(**{**codes, **wrong})


def test_a_new_file_takes_the_old_ones_place_wherever_the_source_names_it(tmp_path, capsys):
    source, tests = tmp_path / "source", tmp_path / "tests"
    for folder in (source, tests):
        folder.mkdir()
    (source / "instinct.py").write_bytes(f'x = 1\nPACKED = "{OLD}"\n'.encode())
    (source / "named.py").write_bytes(f'CUT = {{("p", "{OLD}"): 1, ("q", "{"c" * 64}"): 2}}\r\n'.encode())
    (tests / "test_it.py").write_text(f"{OLD} twice {OLD}")
    (tests / "other.py").write_text("nothing")
    for wrong in ("", "b" * 63, NEW.upper()):
        with pytest.raises(ValueError):
            pack_instinct.pin(wrong, (source, tests))
    pack_instinct.pin(NEW, (source, tests))
    assert capsys.readouterr().out.split() == ["instinct.py", "named.py", "test_it.py"]
    assert (source / "named.py").read_bytes() == f'CUT = {{("p", "{NEW}"): 1, ("q", "{"c" * 64}"): 2}}\r\n'.encode()
    assert (tests / "test_it.py").read_text() == f"{NEW} twice {NEW}"


def test_the_source_names_one_packed_file_everywhere():
    """What pin has to find: no table is left with another."""
    pinned = re.search('^PACKED = "([0-9a-f]{64})"', (pack_instinct.SEMANTIC / "instinct.py").read_text("utf-8"), re.M)[1]
    for path in pack_instinct.SEMANTIC.glob("*.py"):
        assert set(re.findall(r'"instinct-4b-int4", "([0-9a-f]{64})"', path.read_text("utf-8"))) <= {pinned}, path.name
