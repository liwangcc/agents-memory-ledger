"""CUDA sidecar profiles for the pinned Instinct 2B reranker. Imported only by the model runtime."""
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

# srpone/zoowork-instinct-reranker-2b, revision 37e8252adbae8b5c3cf41d8195a031f5d2da0398.
_FILES = {
    "config.json": "ed1c1723241f23f7f4e23430759cbd7dcfb4103cbdfe052bfe7626b57c2615b4",
    "model.safetensors.index.json": "439548d585a6f865a04763f04b369ab312836461bc2592071d466219a4c6addd",
    "model.safetensors-00001-of-00001.safetensors": "9d1a9edc371dd1dd1b067c1302c99122b70132cb1e7d7db029047508c8028a26",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "tokenizer_config.json": "49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c",
}
_ADAPTERS = {
    "6361115acd4a3f687d7158697afdea4ff852384edccabf0d5e998d6b7597893d": 4,
    "14403f7e196e8db08e10f54782223c2448f101664082f4883050bd7c740f1aed": 24,
    "3947ae4f25ac403316082b3ba9521a5969d6bf2954dc83f7c2701550b91b2fa2": 24,
    "5d1c236cde185b6a6c944d48f9d2ec37b2595ff1d824e43569497657232366ac": 24,
    "db39cba3acb750d7c20de26e97455668d32105022afe242c70142392b902e01e": 24,
}
BATCH = {"instinct-2b-bf16": 12, "instinct-2b-int8": 4}


def _sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _validate(directory, adapter):
    depth = _ADAPTERS.get(_sha(adapter))
    if not depth:
        raise ValueError("Unknown Instinct 2B recall adapter")
    # Transformers prefers a single-file checkpoint and may redirect PEFT directories to another base.
    if (directory / "model.safetensors").exists() or (directory / "adapter_config.json").exists():
        raise ValueError("Ambiguous Instinct checkpoint")
    for filename, digest in _FILES.items():
        if _sha(directory / filename) != digest:
            raise ValueError("Unexpected Instinct checkpoint file")
    return depth


class HostLookup(nn.Module):
    """Keep frozen vocabulary tables in RAM. Transfer only the requested rows."""

    def __init__(self, layer):
        super().__init__()
        self.table = layer.weight.detach().cpu()
        self.padding_idx = layer.padding_idx

    def forward(self, ids):
        return F.embedding(ids.cpu(), self.table, self.padding_idx).to(ids.device)


class Int8Linear(nn.Module):
    """Symmetric per-output-channel INT8 weights with BF16 activations and scales."""

    def __init__(self, layer):
        super().__init__()
        if layer.bias is not None:
            raise ValueError("Unexpected bias in Instinct projection")
        w = layer.weight.detach().float()
        scales = (w.abs().amax(-1) / 127).clamp_min(1e-8)
        self.register_buffer("packed", (w / scales[:, None]).round().clamp(-127, 127).to(torch.int8))
        self.register_buffer("scales", scales.bfloat16())

    def forward(self, x):
        return F.linear(x, self.packed.to(x.dtype) * self.scales[:, None])


class Adapted(nn.Module):
    """Rank 16, alpha 16. The two LoRA projections run in BF16, after base quantization."""

    def __init__(self, base, a, b):
        super().__init__()
        self.base = base
        self.enabled = True
        self.register_buffer("a", a.bfloat16())
        self.register_buffer("b", b.bfloat16())

    def forward(self, x):
        if not self.enabled:
            return self.base(x)
        return self.base(x) + F.linear(F.linear(x, self.a), self.b)


def _attach(model, weights, depth):
    if len(model.model.layers) != 24 or depth not in (4, 24):
        raise ValueError("Unexpected Instinct depth")
    projections = []
    for i in range(24 - depth, 24):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            key = f"model.layers.{i}.mlp.{proj}"
            a, b = (weights.pop(f"{key}.lora_{letter}.weight") for letter in ("A", "B"))
            projection = Adapted(model.get_submodule(key), a, b)
            model.set_submodule(key, projection)
            projections.append(projection)
    if weights:
        raise ValueError("Unexpected LoRA tensors")
    # Plain references to the registered modules. The sidecar owns the inference lock.
    model.recall_projections = tuple(projections)


def _compact(model, tokenizer, words):
    """Both causal models have tied embeddings. The service reads just the no/yes logits."""
    if model.lm_head.weight is not model.model.embed_tokens.weight or tokenizer.convert_tokens_to_ids(
            ["no", "yes"]) != words:
        raise ValueError("Unexpected reranker head or vocabulary")
    head = model.lm_head.weight.detach()[words]
    model.model.embed_tokens = HostLookup(model.model.embed_tokens)
    model.lm_head = nn.Linear(head.shape[1], 2, bias=False, dtype=head.dtype)
    model.lm_head.weight = nn.Parameter(head, requires_grad=False)
    return tokenizer, model.eval().cuda(), 1, 0, "cuda"


def _load(path):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    options = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left", **options)
    model, info = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, use_safetensors=True, output_loading_info=True, use_kernels=False, **options)
    if any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise ValueError("Incomplete reranker weights")
    return model.requires_grad_(False), tokenizer


def judge(profile, directory, adapter):
    from safetensors.torch import load_file

    if profile not in BATCH or not torch.cuda.is_bf16_supported():
        raise ValueError("Instinct profiles need CUDA with BF16 support")
    with ThreadPoolExecutor(1) as beside:  # 4.5 GB to hash: nothing is served until it has matched
        checked = beside.submit(_validate, Path(directory), adapter)
        model, tok = _load(directory)
        if profile == "instinct-2b-int8":
            # Pack on CPU before moving the network. The full BF16 checkpoint won't fit on a 4 GiB card.
            layers = [name for name, layer in model.named_modules() if name.startswith("model.layers.")
                      and isinstance(layer, nn.Linear) and layer.out_features >= 128]
            if len(layers) != 150:
                raise ValueError("Unexpected Instinct projection layout")
            for name in layers:
                model.set_submodule(name, Int8Linear(model.get_submodule(name)))
        depth = checked.result()
    _attach(model, load_file(adapter), depth)
    return _compact(model, tok, [2083, 9405])


def reminder(directory, adapter):
    import shared_base

    if not directory or not shared_base.is_base(directory) or (Path(directory) / "adapter_config.json").exists():
        raise ValueError("The reminder needs its own Qwen3-Reranker-0.6B base")
    model, tok = _load(directory)
    result = _compact(model, tok, [2152, 9693])
    held = shared_base.Adapters(model)
    held.attach("keep", adapter)
    held.use("keep")
    return result
