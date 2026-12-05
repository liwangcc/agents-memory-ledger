"""Build the optional Ledger recall judge from the pinned Qwen base and bundled LoRA (CPU)."""
import argparse
import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file

BASE = '27cd75a405b9c1b46b59abfd88aaa209e6fed2a1972cde9b70e7659537c5e65b'
ADAPTER = '5cbe35ca4e4d38bc4dcbdfc607f1e7b8d12d59f9b73cde74e7eef1569e12bde8'
FILES = ('config.json', 'generation_config.json', 'tokenizer_config.json', 'tokenizer.json', 'vocab.json', 'merges.txt', 'chat_template.jinja')


def digest(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def merge(base, output):
    base, output = base.resolve(), output.resolve()
    if output.exists() or output.is_relative_to(base):
        raise ValueError('Choose a new output directory outside the original model.')
    adapter = Path(__file__).with_name('adapter.safetensors')
    model = base / 'model.safetensors'
    if digest(model) != BASE or digest(adapter) != ADAPTER:
        raise ValueError('Wrong base revision or damaged adapter: SHA-256 mismatch. See README.md.')
    w, delta = load_file(model), load_file(adapter)
    for i in range(56):
        key = f"model.layers.{i // 2}.self_attn.{('q_proj', 'v_proj')[i % 2]}.weight"
        w[key] = (w[key].float() + (2 * delta[f'{i}.b']) @ delta[f'{i}.a']).to(w[key].dtype)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / 'merged'
        stage.mkdir()
        for name in FILES:
            shutil.copyfile(base / name, stage / name)
        save_file(w, stage / model.name, metadata={'format': 'pt'})
        stage.rename(output)
    print(f'{output}\nmodel.safetensors SHA-256: {digest(output / model.name)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    merge(args.base, args.out)
