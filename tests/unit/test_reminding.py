"""The reminder to save, told by the sidecar's reminder adapter: a LoRA on the judge's base that gives each sentence
the probability that it states something to keep. No model here: the sidecar's answers are stand-ins that take a
sentence with "copper" in it for one to keep; the adapters' arithmetic is checked on a layer of a few weights, where
torch is installed."""
import pytest

from agents_memory_ledger import config as settings
from agents_memory_ledger import keeping, reminding

CUE = "[Memory] If this message states something worth keeping"
KETTLE = "We log every copper kettle apart from the steel ones."
ASK = "Which row of this sheet has a count?"


def scores(asked=None):
    def ask(sentences, seconds):
        if asked is not None:
            asked.append(list(sentences))
        return [0.93 if "copper" in sentence else 0.04 for sentence in sentences]
    return ask


def test_one_sentence_at_the_bar_is_enough_and_a_failure_leaves_it_to_the_library():
    asked = []
    adapter = reminding.Adapter(scores(asked))
    assert adapter.like(f"{ASK}\n```text\nfrom now on: copper 4\n```\n{KETTLE}\nList only that row.", 1.0) is True
    assert asked == [[ASK, KETTLE, "List only that row."]]  # what the person wrote, not what was pasted with it
    assert adapter.like(ASK, 1.0) is False and adapter.like("ok", 1.0) is False and len(asked) == 2  # nothing to ask
    assert reminding.Adapter(lambda sentences, seconds: [reminding.BAR - 0.01]).like(KETTLE, 1.0) is False

    short = reminding.Adapter(lambda sentences, seconds: [])  # not a probability for each sentence: no answer
    assert short.like(KETTLE, 1.0) is None and short._again > 0

    def down(sentences, seconds):
        raise ConnectionRefusedError("no sidecar")

    adapter._ask = down
    assert adapter.like(KETTLE, 1.0) is None
    adapter._ask = scores(asked)
    assert adapter.like(KETTLE, 1.0) is None and len(asked) == 2  # left alone for a while


def test_a_message_is_reminded_for_by_the_adapter_where_the_sidecar_holds_one(memory, monkeypatch):
    def recall(prompt):
        return memory.recall(prompt, agent="codex", session_id="s", source="person")

    sent, holds = [], {"keep": False}

    def ask(route, body, timeout):
        sent.append(route)
        if route == "/keep":
            return {"scores": scores()(body["sentences"], timeout)}
        raise ConnectionRefusedError(route)  # the library's own request: nothing embeds here

    monkeypatch.setattr(memory, "_ask", ask)
    monkeypatch.setattr(memory.provider, "prefetch", lambda query, session_id="": "")  # the engine's own lookups aside
    monkeypatch.setattr(memory.provider, "_judge_status", lambda: {"ok": True, "judge": True, **holds})
    assert recall(KETTLE)["reminded"] == "" and sent == []  # no sidecar for this store: nothing is sent anywhere
    monkeypatch.setattr(memory.provider, "_sem_enabled", True)
    monkeypatch.setattr(memory.provider, "_judge", True)
    assert recall(KETTLE)["reminded"] == "" and "/keep" not in sent  # a sidecar without the adapter (a CPU): the library
    holds["keep"] = True
    found = recall(KETTLE)
    assert CUE in found["context"] and found["reminded"] == "adapter" and sent[-1] == "/keep"
    assert recall(ASK)["reminded"] == ""
    asked = sent.count("/keep")
    # a word of the word list in a sentence the adapter reads: the adapter's answer stands, either way
    assert recall("From now on, log the copper kettles apart.")["reminded"] == "adapter"
    assert recall("From now on, log the steel kettles apart.")["reminded"] == ""
    assert sent.count("/keep") == asked + 2 == 4
    # said outright, too short for the adapter to read, or holding a credential: the word list, and nothing is sent
    for prompt in ("记住：钢壶和铜壶分开记。", "改天吧", f"From now on the steel kettle's key is sk-proj-{'a1B2' * 12}."):
        assert recall(prompt)["reminded"] == "words", prompt
    assert recall(f"The copper kettle's key is sk-proj-{'a1B2' * 12}.")["reminded"] == ""  # a credential: not sent
    assert sent.count("/keep") == 4
    assert memory.saving["by_adapter"] == 2 and memory.saving["by_meaning"] == 0 and memory.saving["reminded"] == 5

    # the adapter gives no answer: the library is asked in its place
    memory._reminding = reminding.Adapter(lambda sentences, seconds: (_ for _ in ()).throw(TimeoutError()))
    keep, plain = keeping.lists()
    memory._keeping = keeping.Library(lambda texts, seconds: [
        [1.0, 0.0] if text in keep else [0.0, 1.0] if text in plain else [0.8, 0.6] for text in texts])
    memory._keeping.load()
    assert recall("We keep every copper kettle on the top shelf.")["reminded"] == "meaning"
    assert recall("From now on, log the steel kettles apart.")["reminded"] == "words"  # no model answered: the word list


def test_memory_toml_names_the_adapters_and_says_when_the_reminder_has_no_base(tmp_path):
    def load(text):
        (tmp_path / "memory.toml").write_text(text, encoding="utf-8")
        return settings.load(tmp_path, {})

    models = settings.load(tmp_path, {}).values["models"]
    assert models["reranker"]["adapter"] == ""
    assert models["reminder"] == {"enabled": True, "adapter": "", "model": ""}
    reranker = '[models.reranker]\nenabled = true\nmodel = "models/base"\n'
    whole = load(reranker + 'adapter = "models/recall.safetensors"\n[models.reminder]\nadapter = "models/keep-lora"\n')
    assert not whole.warnings and whole.values["models"]["reminder"]["adapter"] == "models/keep-lora"
    for lacking in (reranker, reranker.replace("true", "false") + 'adapter = "models/recall.safetensors"\n'):
        alone = load(lacking + '[models.reminder]\nadapter = "models/keep-lora"\n')  # it loads all the same
        assert [w for w in alone.warnings if w.startswith("models.reminder.adapter has no effect")], alone.warnings


def test_an_attached_layer_adds_what_the_adapter_in_use_says(tmp_path):
    torch = pytest.importorskip("torch")
    save_file = pytest.importorskip("safetensors.torch").save_file
    import importlib.util
    import json
    from pathlib import Path

    path = Path(settings.__file__).parent / "engine" / "semantic" / "shared_base.py"  # as the sidecar loads it: by its file
    spec = importlib.util.spec_from_file_location("am_test_shared_base", path)
    shared_base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shared_base)

    torch.manual_seed(0)
    model, inner, layer, attention = (torch.nn.Module() for _ in range(4))
    attention.q_proj, attention.v_proj = (torch.nn.Linear(4, 6, bias=False) for _ in range(2))
    layer.self_attn, inner.layers, model.model = attention, torch.nn.ModuleList([layer]), inner
    recall = {f"{i}.{part}": torch.randn(shape) for i in range(2) for part, shape in (("a", (2, 4)), ("b", (6, 2)))}
    save_file(recall, tmp_path / "recall.safetensors")  # the recall adapter's own layout: q_proj, then v_proj
    name = "base_model.model.model.layers.0.self_attn.q_proj.lora_{}.weight"
    keep = {name.format("A"): torch.randn(2, 4), name.format("B"): torch.randn(6, 2)}
    (tmp_path / "keep").mkdir()
    save_file(keep, tmp_path / "keep" / "adapter_model.safetensors")  # a PEFT directory: q_proj alone, alpha 8 at rank 2
    (tmp_path / "keep" / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 8}), encoding="utf-8")

    held = shared_base.Adapters(model)
    held.attach("judge", tmp_path / "recall.safetensors")
    held.attach("keep", tmp_path / "keep")
    x = torch.randn(3, 4)
    q, v = attention.q_proj.weight, attention.v_proj.weight
    merged = {None: (q, v), "judge": (q + 2 * recall["0.b"] @ recall["0.a"], v + 2 * recall["1.b"] @ recall["1.a"]),
              "keep": (q + 4 * keep[name.format("B")] @ keep[name.format("A")], v)}
    for use in (None, "judge", "keep", "judge", None):  # switched back and forth: nothing of the last one stays
        held.use(use)
        for layer_, weight in zip((attention.q_proj, attention.v_proj), merged[use]):
            assert torch.allclose(layer_(x), x @ weight.T, atol=1e-5), use
    assert len(attention.q_proj._forward_hooks) == 1  # two adapters on a layer: one hook
