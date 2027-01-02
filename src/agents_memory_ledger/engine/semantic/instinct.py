"""CUDA sidecar profiles for the pinned Instinct rerankers, 2B and 4B. Imported only by the model runtime."""
import bisect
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
# The 4B in four bits and its LoRA in one file, as training/pack_instinct.py makes it ("pin" puts a new one's hash here and in
# the tables that go by it: it is what judge_adapter_sha256 says); the config and the tokenizer are the base's.
PACKED = "e52497cb8986e54be885cf4b355c2ca9c535a8349f8c9f7246495430d95b91eb"
_FILES_4B = {
    "config.json": "ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670",
    "model.safetensors": PACKED,
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "tokenizer_config.json": "316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8",
}
_ADAPTERS = {
    "14403f7e196e8db08e10f54782223c2448f101664082f4883050bd7c740f1aed": 24,
    "3947ae4f25ac403316082b3ba9521a5969d6bf2954dc83f7c2701550b91b2fa2": 24,
    "993dabe341f1afb4a11065269626eae4c9a550105da0136138b589a8f87068a4": 24,
    "5d1c236cde185b6a6c944d48f9d2ec37b2595ff1d824e43569497657232366ac": 24,
    "db39cba3acb750d7c20de26e97455668d32105022afe242c70142392b902e01e": 24,
}
# adapter-24l-mlp-e2 was trained on from adapter-24l-e2, with which the limits were measured, and reads higher in the middle and
# lower at the ends, right and wrong alike. Its readings are put back by a rising line of knots, (what it reads, what that one
# would), so that one set of limits means the same for both (training/runs/hard-20261226/rescale.py). Not the base's own readings.
SCALE = {"993dabe341f1afb4a11065269626eae4c9a550105da0136138b589a8f87068a4": (
    (-11.863, -12.01), (-10.768, -10.823), (-10.261, -10.274), (-9.767, -9.827), (-9.261, -9.323), (-8.775, -8.878), (-8.283, -8.428), (-7.774, -7.906),
    (-7.274, -7.459), (-6.791, -7.077), (-6.294, -6.668), (-5.781, -6.096), (-5.283, -5.637), (-4.771, -5.148), (-4.284, -4.408), (-3.767, -4.025),
    (-3.296, -3.88), (-2.795, -3.073), (-2.291, -2.803), (-1.804, -2.374), (-1.297, -2.364), (-0.802, -1.27), (0.223, -1.26), (0.735, -0.409),
    (1.682, 0.35), (2.73, 1.762), (3.235, 2.741), (3.746, 3.198), (4.249, 3.902), (4.734, 4.354), (5.228, 5.375), (5.738, 5.925),
    (6.212, 6.395), (6.713, 7.017), (7.226, 7.515), (7.725, 7.957), (8.205, 8.37), (8.726, 8.827), (9.45, 9.348))}
BATCH = {"instinct-2b-bf16": 12, "instinct-2b-int8": 4, "instinct-4b-int4": 4}


def on_scale(knots, values):
    """Between two knots by a straight line, beyond the ends by their distance."""
    out = []
    for v in values:
        i = min(max(bisect.bisect_right([a for a, _ in knots], v), 1), len(knots) - 1)
        (a, b), (c, d) = knots[i - 1], knots[i]
        out.append(b + v - a if v < a else d + v - c if v > c else b + (v - a) * (d - b) / (c - a))
    return out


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
        return F.linear(x, self.packed * self.scales.to(x.dtype)[:, None])  # one kernel unpacks: converting first took two


class Int4Linear(nn.Module):
    """Four bits a weight, two weights a byte: row n lies in the low half of a byte, row n + half in the high. Every 32 of a row
    share an FP16 scale and the value that stands for 0."""

    GROUP = 32

    def __init__(self, packed, scales, starts):
        super().__init__()
        shape = 2 * len(packed), packed.shape[1] // self.GROUP, 1
        if packed.dtype != torch.uint8 or packed.shape[1] % self.GROUP or any(
                t.shape != shape or t.dtype != torch.float16 for t in (scales, starts)):
            raise ValueError("Unexpected Instinct projection")
        self.register_buffer("packed", packed)
        self.register_buffer("scales", scales)
        self.register_buffer("starts", starts)

    def weight_in(self, dtype):
        out = torch.empty(2 * len(self.packed), self.packed.shape[1] // self.GROUP, self.GROUP, dtype=dtype, device=self.packed.device)
        for codes, some, scales, starts in zip((self.packed & 15, self.packed >> 4), out.chunk(2), self.scales.chunk(2), self.starts.chunk(2)):
            torch.addcmul(starts, codes.view_as(some), scales, out=some)  # worked out in FP16, which is finer than BF16 here
        return out.flatten(1)

    def forward(self, x):
        return F.linear(x, self.weight_in(x.dtype))


class Adapted(nn.Module):
    """A projection and its LoRA, whose two projections run in BF16, after base quantization. Nothing is scaled: the 2B's are of rank
    16 with alpha 16, and the 4B's was taught without an alpha, and is of any rank."""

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
    if len(model.model.layers) != 24 or depth != 24:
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


def _validate_packed(directory):
    if any((directory / name).exists() for name in ("adapter_config.json", "added_tokens.json", "special_tokens_map.json")):
        raise ValueError("Ambiguous Instinct 4B directory")
    for filename, digest in _FILES_4B.items():
        if _sha(directory / filename) != digest:
            raise ValueError("Unexpected Instinct 4B file")


def _load_packed(path):
    """The 4B from its packed file: each tensor goes to the card as it is, but for the vocabulary table. Its LoRA is in the four
    bits, and lies beside the small projections alone: it cannot be switched off, and nothing is listed to be."""
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    options = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left", **options)
    with torch.device("meta"):  # the shape alone: no weights are made up first
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(path, **options), dtype=torch.bfloat16)
    file = Path(path) / "model.safetensors"
    body, weights = model.model, load_file(file)
    body.rotary_emb = type(body.rotary_emb)(model.config)  # worked out from the config, and in no file
    names = {part: [k.removesuffix(part) for k in weights if k.endswith(part)] for part in (".packed", ".a")}
    take = lambda name, *parts: [weights.pop(f"{name}.{part}").cuda() for part in parts]
    for name in names[".packed"]:
        model.set_submodule(name, Int4Linear(*take(name, "packed", "scales", "starts")))
    beside = {name: take(name, "a", "b") for name in names[".a"]}
    weights.pop("model.embed_tokens.weight")
    left = model.load_state_dict({k: v.cuda() for k, v in weights.items()}, strict=False, assign=True).unexpected_keys
    weights.clear()  # and so the file is let go: mapped again, all it has in RAM is the rows that are looked up
    model.lm_head.weight = body.embed_tokens.weight = nn.Parameter(load_file(file)["model.embed_tokens.weight"], requires_grad=False)
    for name, (a, b) in beside.items():
        model.set_submodule(name, Adapted(model.get_submodule(name), a, b))
    if left or not beside or any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise ValueError("Unexpected or missing Instinct 4B tensors")
    model.recall_projections = ()
    return model.requires_grad_(False), tokenizer


def judge(profile, directory, adapter):
    from safetensors.torch import load_file

    if profile not in BATCH or not torch.cuda.is_bf16_supported():
        raise ValueError("Instinct profiles need CUDA with BF16 support")
    if profile == "instinct-4b-int4":  # *adapter*: in the directory's one file
        with ThreadPoolExecutor(1) as beside:
            checked = beside.submit(_validate_packed, Path(directory))
            model, tok = _load_packed(directory)
            checked.result()
        return _compact(model, tok, [2083, 9405])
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
