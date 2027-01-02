"""The 4B as the product loads it, in one file of 3.5 GB: the base (srpone/zoowork-instinct-reranker-4b, revision f35ddfd6, 9.3 GB) and
a LoRA trained on it. The LoRA of the large projections was put into them before they were squeezed into the four bits that were
chosen for what they read; that of the small ones lies beside them (the layout is instinct.Int4Linear's). The file of the four bits
says which LoRA is left: "lora" in its metadata, the SHA-256 of that file.

    python training/pack_instinct.py <base dir> <what is left of the lora.safetensors> <four bits.safetensors> <out dir>
    python training/pack_instinct.py pin <SHA-256 of the new model.safetensors>      where the source is: it takes the old one's place

The first needs no card, and the same files give the same bytes. The second leaves the bars as they are
(engine/semantic/chosen.py); the locked files it changes are to be registered again (training/profile_replay.py).
"""
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

SEMANTIC = Path(__file__).resolve().parents[1] / "src/agents_memory_ledger/engine/semantic"
TESTS = Path(__file__).resolve().parents[1] / "tests/unit"
BASE = {
    "config.json": "ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670",
    "model.safetensors-00001-of-00002.safetensors": "6ffc0cd38a27b46d2dbd7f3de66b84b8ec1196d39b36637786f444f363b33973",
    "model.safetensors-00002-of-00002.safetensors": "daaa40f9def7b6e838b2a3a49119b26e2261db3fe4a5da43bf3713b22290b468",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "tokenizer_config.json": "316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8",
}
WORDS = "model.language_model."  # the rest of the base reads pictures, or guesses several tokens ahead
LARGE = 256  # a projection with as many rows and columns, and no other, is in four bits


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def gathered(base, lora, four):
    """The tensors of the packed file, from the open safetensors files of each (*base*: several): the four bits stand for the base's
    own large projections, and what is left of the LoRA lies beside its small ones. All in the types they are used in: Transformers
    makes the base's few in FP32 BF16."""
    from_base = {"model." + k.removeprefix(WORDS): (f, k) for f in base for k in f.keys() if k.startswith(WORDS)}
    shapes = {k.removesuffix(".weight"): tuple(f.get_slice(name).get_shape()) for k, (f, name) in from_base.items() if ".layers." in k}
    shapes = {name: shape for name, shape in shapes.items() if len(shape) == 2}  # its projections, all of them
    large = {name for name, shape in shapes.items() if min(shape) >= LARGE}
    want = {f"{n}.{part}": shape for n in large for part, shape in (
        ("packed", (shapes[n][0] // 2, shapes[n][1])), *((part, (shapes[n][0], shapes[n][1] // 32, 1)) for part in ("scales", "starts")))}
    _same("four bits", want, four)
    rank = lora.get_slice(min(lora.keys())).get_shape()[0]
    _same("LoRA", {f"{n}.{part}": shape for n, (rows, columns) in shapes.items() for part, shape in (("a", (rank, columns)), ("b", (rows, rank)))}, lora)
    beside = {k: lora.get_tensor(k) for k in lora.keys()}
    wrong = sorted(k for k, t in beside.items() if bool(t.any()) == (k.rpartition(".")[0] in large))
    if wrong:
        raise ValueError(f"The LoRA has to be 0 where it was put into the four bits, and nowhere else: {wrong[:3]} of {len(wrong)}")
    tensors = {k: f.get_tensor(name) for k, (f, name) in from_base.items() if k.removesuffix(".weight") not in large}
    tensors |= {k: four.get_tensor(k) for k in want} | {k: t for k, t in beside.items() if k.rpartition(".")[0] not in large}
    return {name: tensors[name].bfloat16() if str(tensors[name].dtype) == "torch.float32" else tensors[name] for name in sorted(tensors)}


def _same(what, want, file):
    """That *file* has the tensors of *want*, {name: shape}, and no other."""
    found = {k: tuple(file.get_slice(k).get_shape()) for k in file.keys()}
    wrong = sorted(k for k in want.keys() | found.keys() if want.get(k) != found.get(k))
    if wrong:
        raise ValueError(f"The {what} are not this base's: {wrong[:3]} of {len(wrong)}")


def pack(base, lora, four, out):
    from safetensors import safe_open
    from safetensors.torch import save_file

    base, out = Path(base), Path(out)
    wrong = [name for name, digest in BASE.items() if sha(base / name) != digest]
    if wrong:
        raise ValueError(f"Not the pinned base: {wrong}")
    shards = [safe_open(base / name, "pt") for name in BASE if name.startswith("model")]
    four_bits = safe_open(four, "pt")
    with_lora = (four_bits.metadata() or {}).get("lora")
    if with_lora is None:
        raise ValueError("The four bits do not say which LoRA they were made with (\"lora\" in their metadata)")
    if with_lora != sha(lora):
        raise ValueError("The LoRA is not what was left when these four bits were made")
    tensors = gathered(shards, safe_open(lora, "pt"), four_bits)
    out.mkdir(parents=True, exist_ok=True)
    told = json.dumps({"base": "srpone/zoowork-instinct-reranker-4b@f35ddfd6", "lora": sha(lora), "four_bits": sha(four), "merged": True}, sort_keys=True)
    save_file(tensors, out / "model.safetensors", metadata={"made_of": told})  # one key: two are written in any order
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "LICENSE"):
        shutil.copyfile(base / name, out / name)
    print(len(tensors), "tensors,", (out / "model.safetensors").stat().st_size, "bytes of", told)
    print("python training/pack_instinct.py pin", sha(out / "model.safetensors"))


def pin(digest, folders=(SEMANTIC, TESTS)):
    """Put *digest* wherever the source has the hash of the packed file it loads now."""
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Not a SHA-256")
    old = re.search(r'^PACKED = "([0-9a-f]{64})"', (folders[0] / "instinct.py").read_text("utf-8"), re.M)[1]
    for path in sorted(path for folder in folders for path in folder.glob("*.py")):
        text = path.read_bytes()
        if old.encode() in text:
            path.write_bytes(text.replace(old.encode(), digest.encode()))
            print(path.name)


if __name__ == "__main__":
    pin(sys.argv[2]) if sys.argv[1:2] == ["pin"] and len(sys.argv) == 3 else pack(*sys.argv[1:])
