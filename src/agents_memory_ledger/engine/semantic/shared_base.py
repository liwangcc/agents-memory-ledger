"""LoRA adapters on one loaded base: each is attached once and one is in use at a time, so the judge and the
reminder share the base's weights (the sidecar holds one Qwen3-Reranker-0.6B for both). What an attached layer adds
is what PEFT adds for an adapter it has not merged, in the same order and types (the adapter in float32 over a
bfloat16 base), so a score here is the score the adapter was accepted by. PEFT itself is not needed."""
import hashlib
import json
from pathlib import Path

# model.safetensors of Qwen/Qwen3-Reranker-0.6B at e61197ed: the base the bundled adapters were trained on
# (models/recall-lora, models/keep-lora). On any other weights, a merged model's too, their scores mean nothing.
BASE_SHA256 = "27cd75a405b9c1b46b59abfd88aaa209e6fed2a1972cde9b70e7659537c5e65b"
_RECALL_SCALE = 2.0  # the recall adapter's own file has no config: rank 16 at alpha 32 (models/recall-lora/merge.py)


def is_base(directory) -> bool:
    digest = hashlib.sha256()
    with (Path(directory) / "model.safetensors").open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest() == BASE_SHA256


def read(path) -> tuple[float, dict]:
    """(scale, {module name: (A, B)}) of an adapter: a PEFT directory (adapter_config.json and
    adapter_model.safetensors), or the recall adapter's own file (models/recall-lora/adapter.safetensors)."""
    from safetensors.torch import load_file

    path = Path(path)
    if path.is_dir():
        config = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
        tensors = load_file(path / "adapter_model.safetensors")
        head, tail = "base_model.model.", ".lora_A.weight"
        names = [key[len(head):-len(tail)] for key in tensors if key.endswith(tail)]
        return config["lora_alpha"] / config["r"], {
            name: (tensors[f"{head}{name}{tail}"], tensors[f"{head}{name}.lora_B.weight"]) for name in names}
    tensors = load_file(path)
    return _RECALL_SCALE, {f"model.layers.{i // 2}.self_attn.{('q_proj', 'v_proj')[i % 2]}":
                           (tensors[f"{i}.a"], tensors[f"{i}.b"]) for i in range(len(tensors) // 2)}


class Adapters:
    """The adapters attached to *model*. use(name) says which one its layers add from then on; None: the base alone."""

    def __init__(self, model):
        self._model, self._held, self.active = model, {}, None

    def attach(self, name: str, path) -> None:
        scale, weights = read(path)
        device = next(self._model.parameters()).device
        for module_name, (a, b) in weights.items():
            module = self._model.get_submodule(module_name)
            if module not in self._held:
                self._held[module] = {}
                module.register_forward_hook(self._add)
            self._held[module][name] = (a.to(device), b.to(device), scale)

    def use(self, name: str | None) -> None:
        self.active = name

    def _add(self, module, args, out):
        from torch.nn.functional import linear

        held = self._held[module].get(self.active)
        if held is None:
            return None
        a, b, scale = held
        return (out + linear(linear(args[0].to(a.dtype), a), b) * scale).to(out.dtype)
