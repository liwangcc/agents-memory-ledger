# Reminder LoRA for Qwen3-Reranker-0.6B

**English** | [简体中文](README.zh-CN.md)

[`adapter_model.safetensors`](adapter_model.safetensors) contains the trained LoRA weights (9,189,904 bytes); with `adapter_config.json` this folder is a standard PEFT directory. The adapter tells whether a sentence a user wrote states something they will want known in later sessions: a preference, a rule, a decision, a correction, a fact about themselves or their projects, something put off for later. Ledger uses that only to decide whether to remind the model at work that the message may be worth saving; what is saved, and whether, stays that model's decision. It is **not a chat model**.

The base is [Qwen/Qwen3-Reranker-0.6B, Apache-2.0](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B/tree/e61197ed45024b0ed8a2d74b80b4d909f1255473); this repository does not redistribute it. Training used only the synthetic sentences in this repository (`training/keeping/`). The recipe and the acceptance rules are in [docs/TRAINING.md](../../docs/TRAINING.md); this adapter's training record is `training/runs/keep-q3r-0.6b-20261209-5`.

## Measured

On 2026-12-09, on 100 messages nothing had been tuned by (50 that state something to keep, 50 ordinary), reminding at a probability of 0.5:

| | Reminded for (of 50 to keep) | Reminded for nothing (of 50 ordinary) |
|---|---:|---:|
| This adapter | 50 | 3 |
| Ledger's built-in library and word list | 29 | 14 |

Every run is in [docs/TRAINING-RESULTS.md](../../docs/TRAINING-RESULTS.md) (Chinese). The adapter is used on CUDA only: a message takes about 50 ms on a laptop GPU and 0.9 to 2.4 seconds on a CPU.

## Enable it in Ledger

It rides the same base as the recall LoRA ([`models/recall-lora`](../recall-lora/)), which is loaded once. The reranker therefore has to be given as the official base plus its adapter, not as a directory `merge.py` made.

Skip the download if you already have the official base at this revision:

```sh
hf download Qwen/Qwen3-Reranker-0.6B --revision e61197ed45024b0ed8a2d74b80b4d909f1255473 --local-dir ./models/qwen3-base
```

For a **fresh install**, you can enable BGE-M3 + official base + `recall-lora` + `keep-lora` in one command from the repository root:

```powershell
$modelPython = python -c "import sys; print(sys.executable)"
agents-memory-ledger setup `
  --semantic-python "$modelPython" `
  --embedding-model (Resolve-Path ./models/bge-m3).Path `
  --reranker-model (Resolve-Path ./models/qwen3-base).Path `
  --reranker-adapter (Resolve-Path ./models/recall-lora/adapter.safetensors).Path `
  --reminder-adapter (Resolve-Path ./models/keep-lora).Path
```

Save reminders have been off by default since 2026-12-17. The `setup` above only records the adapter path; run `agents-memory-ledger config --set models.reminder.enabled true` to turn reminders on.

On an installation that already has semantic recall on, run this in **Windows PowerShell** from the repository root:

```powershell
agents-memory-ledger config `
  --set models.reranker.enabled true `
  --set models.reranker.model (Resolve-Path ./models/qwen3-base).Path `
  --set models.reranker.adapter (Resolve-Path ./models/recall-lora/adapter.safetensors).Path `
  --set models.reminder.adapter (Resolve-Path ./models/keep-lora).Path `
  --set models.reminder.enabled true
agents-memory-ledger service stop
agents-memory-ledger doctor
```

After `service stop`, the next client starts the service and its sidecar with the new settings. The sidecar's Python needs PyTorch, `transformers` and `safetensors`; PEFT is not required. When it starts, the sidecar checks the base's SHA-256 and loads no reranker on a mismatch. Without CUDA it does not load this adapter, and the built-in library keeps deciding the reminders. `doctor` says whether the sidecar holds it.

## Checksums (SHA-256)

- Official base `model.safetensors`: `27cd75a405b9c1b46b59abfd88aaa209e6fed2a1972cde9b70e7659537c5e65b`
- This folder's `adapter_model.safetensors`: `2f1e044da58070ccf9df9f712c6e639eab399863a205171e77198ead15ea7db6`
