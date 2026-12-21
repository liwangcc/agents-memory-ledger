# Memory recall LoRA for Qwen3-Reranker-0.6B

**English** | [简体中文](README.zh-CN.md)

Use this optional reranker to score whether a stored fact helps answer the current message. It is **not a chat model**. [`adapter.safetensors`](adapter.safetensors) contains the trained LoRA weights (9,183,288 bytes). The [official Qwen base](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B/tree/e61197ed45024b0ed8a2d74b80b4d909f1255473) is licensed under Apache-2.0 and is downloaded separately. Training used [public synthetic stores](https://github.com/liwangcc/hermes-optimization/tree/9305d5112f2b461d1a4704db269a670638a56924/memory/recall-race/finetune), not personal memory.

## Enable it in Ledger (recommended: shared base, no merge needed)

Run from the **repository root**, using your model Python environment (PyTorch, `safetensors`, `transformers`, `sentence-transformers`, and the Hugging Face `hf` CLI; `peft` is **not** required). Skip a download if you already have the corresponding local model. Use the pinned Qwen revision; the sidecar verifies the base SHA-256 on startup.

```sh
hf download BAAI/bge-m3 --local-dir ./models/bge-m3
hf download Qwen/Qwen3-Reranker-0.6B --revision e61197ed45024b0ed8a2d74b80b4d909f1255473 --local-dir ./models/qwen3-base
```

Then enable **BGE-M3 + official Qwen3-Reranker-0.6B base + `recall-lora` + `keep-lora`** in one command (**Windows PowerShell**):

```powershell
$modelPython = python -c "import sys; print(sys.executable)"
agents-memory-ledger setup --no-agents `
  --semantic-python "$modelPython" `
  --embedding-model (Resolve-Path ./models/bge-m3).Path `
  --reranker-model (Resolve-Path ./models/qwen3-base).Path `
  --reranker-adapter (Resolve-Path ./models/recall-lora/adapter.safetensors).Path `
  --reminder-adapter (Resolve-Path ./models/keep-lora).Path
```

Both `recall-lora` and [`keep-lora`](../keep-lora/) ride the same 0.6B base loaded once (~2.4–2.6 GiB dedicated VRAM peak on Windows CUDA, including BGE-M3). Omit `--reminder-adapter` if you only want recall reranking. Check `agents-memory-ledger status` and `agents-memory-ledger doctor` to verify `judge_loaded: true` (save reminders are off by default for now, so `reminder_loaded: false` is expected).

## Alternative: pre-merged weights (`merge.py`)

If you want a standalone merged directory for recall reranking alone (note: a pre-merged directory **cannot** share the base with `keep-lora`):

```sh
python models/recall-lora/merge.py --base ./models/qwen3-base --out ./models/qwen3-recall-ft
```

The script merges `q_proj` and `v_proj` on all 28 layers (rank 16, scale 2) on CPU. The base is left intact. Use a new output directory and allow about 1.2 GB for it in addition to the downloaded models, then pass `--reranker-model ./models/qwen3-recall-ft` to `setup` without `--reranker-adapter`.

`--no-agents` leaves client adapters alone. Cloning the repository does not switch an existing installation. Applying the weights does not import the historical experiment’s refitted coefficients: **276/300 is a predecessor result**, not a quality guarantee for your store. [Results and scope](../../README.md#benchmarks--resource-footprint)

## SHA-256 checksums

| File | SHA-256 |
|---|---|
| Pinned base `model.safetensors` | `27cd75a405b9c1b46b59abfd88aaa209e6fed2a1972cde9b70e7659537c5e65b` |
| Bundled `adapter.safetensors` | `5cbe35ca4e4d38bc4dcbdfc607f1e7b8d12d59f9b73cde74e7eef1569e12bde8` |
| Reference CPU-merged `model.safetensors` | `6cac4d1022d65749a500a0dbabf8944581c165b59d17986c7282605c5a80d3e3` |

The reference merge matched the original experimental weights byte for byte.
