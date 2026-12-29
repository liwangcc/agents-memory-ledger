# Instinct 2B Recall Adapter

New installs on RTX 30-series or newer NVIDIA GPUs with native BF16 and ≥4 GB VRAM use the bundled 24-layer LoRA (`adapter-24l-mlp-e2.safetensors`) with the `instinct-2b-int8` profile by default (`install.ps1 -Full` selects it automatically).

> **Retired configurations:** The older 4-layer adapter (`adapter.safetensors`), the Qwen3-Reranker-0.6B `standard` profile (`models/recall-lora`), and the saving-reminder stack (`models/keep-lora`, `models.reminder`, `models.decision`) have been removed from the repository.

## Install and enable

Start with a working local BGE-M3 setup. Download the pinned **text reranker** `srpone/zoowork-instinct-reranker-2b` at revision `37e8252adbae8b5c3cf41d8195a031f5d2da0398`. Keep the original filenames:

```powershell
hf download srpone/zoowork-instinct-reranker-2b --revision 37e8252adbae8b5c3cf41d8195a031f5d2da0398 --local-dir ./models/instinct-base
```

Use a CUDA installation of PyTorch with BF16 support (Windows INT8 was tested with PyTorch 2.11.0+cu128 and Transformers 5.8.1). Both profiles (`instinct-2b-int8` and `instinct-2b-bf16`) load the same local base; use `adapter-24l-mlp-e2.safetensors` with INT8 and `adapter-24l-e2.safetensors` with BF16, each measured that way. The sidecar verifies the base weights, index, model config, tokenizer files, and adapter SHA-256 in parallel with loading before serving. Inference is 100% offline.

In `memory.toml` (paths may be absolute or relative to the data directory):

```toml
[recall]
semantic_timeout_ms = 3000
# Optional: enable wide explicit search (uses bare 2B base, temporarily disabling the adapter)
explicit_wide = false

[models.reranker]
enabled = true
profile = "instinct-2b-int8"
model = "C:/ledger/models/instinct-base"
adapter = "C:/ledger/models/instinct-2b/adapter-24l-mlp-e2.safetensors"
# Optional: hs-rerank-1 prefilter directory when explicit_wide = true
wide_hs = ""
```

### Choosing between `instinct-2b-int8` and `instinct-2b-bf16`

- **`instinct-2b-int8` (default):** Targets 4–8 GB NVIDIA GPUs (~3.1 GiB peak VRAM on a 4060 Laptop). Uses per-output-channel INT8 base weights with BF16 activations/LoRA, up to 4 pairs per batch. Includes calibrated push limits and **long-message sentence splitting** (up to 32 sentences, including comma-only stretches, 5 closest pairs; two in a row as one text, 3 facts). `adapter-24l-mlp-e2` has two sets of limits, one for short messages (up to 60, a Chinese character counting 2) and one for longer ones; `adapter-24l-e2` keeps the single set it was calibrated with (0.10 for the message, 0.40 for a sentence, 0.50 for two in a row, or 0.90 beside another fact).
- **`instinct-2b-bf16`:** For GPUs with ≥6 GiB free VRAM for the service. Up to 12 pairs per batch, faster on higher-VRAM cards (e.g. RTX 3080/4080/4090). Uses the default 0.20 push threshold (sentence splitting is currently enabled only for `instinct-2b-int8` with either bundled adapter, the combinations that were measured).

Both profiles keep vocabulary tables in host RAM and compute only the `no`/`yes` output logits.

After saving `memory.toml`, restart the service (`agents-memory-ledger service stop` then `agents-memory-ledger service start`), wait for cold start (~17 s measured on Windows after startup optimizations), and verify with `agents-memory-ledger status` (`judge_loaded: true`, `judge_profile: "instinct-2b-int8"`) and `agents-memory-ledger doctor`.

## Provenance and measurements

[Training depth, precision and HTTP service measurements (中文)](EVALUATION.zh-CN.md)

- `adapter-24l-mlp-e2.safetensors` (default since 2026-12-28, `SHA-256: 993dabe341f1afb4a11065269626eae4c9a550105da0136138b589a8f87068a4`) was trained on from `adapter-24l-e2` for two epochs, same layers and size, with message-to-agent data added. Against `adapter-24l-e2` with its own limits, through the product: on 777 messages 48 wrong facts fewer (155 to 107) and 3 right ones more (437 to 440); on 784 others 37 wrong fewer and 13 right more; on 3,653 development messages, half of which its limits were picked on, 375 more right and 89 more wrong; on LoCoMo before a turn F1 41.73 to 42.34. In its exam, before the fact that reads best of all was given on less, it had missed one bound set beforehand (13 right facts fewer), and it was adopted with that known; that last rule was added after both exams had been seen, so they are no blind test of it ([results, 中文](../../training/runs/mlp-20261228/README.md)).
- `adapter-24l-e2.safetensors` stays for installations that name it and for BF16. It is epoch 2 of the 24-layer recall LoRA (`SHA-256: 3947ae4f25ac403316082b3ba9521a5969d6bf2954dc83f7c2701550b91b2fa2`), covering MLP `gate_proj`, `up_proj`, and `down_proj` across all 24 layers (`r=16`, `alpha=16`, 9,437,184 trainable parameters, `lr=5e-5`).
- `adapter-24l-e2` passed the blind held-out acceptance set R-A1 ([results, 中文](../../results/recall-acceptance-20261216/README.md)) and calibrated to threshold `0.10` on R-A2 ([results, 中文](../../results/recall-acceptance-20261217/README.md)).
- Long-message sentence splitting + comma-only stretches verified on unseen groups ([results, 中文](../../training/runs/prompt-noise-20261221/README.md)).
- Explicit wide search (`explicit_wide = true`) with bare Instinct 2B base / optional `hs-rerank-1` prefilter measured on LoCoMo & LongMemEval ([results, 中文](../../results/sidecar-20261220/README.md)).
