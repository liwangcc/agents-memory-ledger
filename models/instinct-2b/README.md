# Instinct 2B recall adapter

New installs on RTX 30-series or newer NVIDIA GPUs with 4 GB or more use the 24-layer adapter with the `instinct-2b-int8` profile by default (`install.ps1 -Full` picks it; `-Standard` keeps the 0.6B). The four-layer adapter is also bundled. Existing installations do not switch on their own: rerun `install.ps1 -Full` or edit the settings as below. The default display thresholds, five nearest CUDA candidates, two-hop checks and 500-character query limit stay in effect.

## Install and enable

Start with a working local BGE-M3 setup. Download the **text reranker** `srpone/zoowork-instinct-reranker-2b` at revision `37e8252adbae8b5c3cf41d8195a031f5d2da0398`. Keep the original filenames. With the Hugging Face CLI installed, run the following from the repository root.

```powershell
hf download srpone/zoowork-instinct-reranker-2b --revision 37e8252adbae8b5c3cf41d8195a031f5d2da0398 --local-dir ./models/instinct-base
```

Use a CUDA installation of PyTorch with BF16 support. Windows INT8 was tested with PyTorch 2.11.0+cu128 and Transformers 5.8.1. Both profiles load the same local base and the adapter in this directory. The sidecar checks the base weights, index, model config, tokenizer files and adapter digest before serving. Inference is offline. Keep the base separate from this adapter directory.

For a working standard installation, save the existing settings and edit the corresponding sections of `memory.toml` in place. Use absolute paths or paths relative to the data directory. Replace the sample root with your checkout location. The reminder section is optional. If you use it, keep the unmerged Qwen3-Reranker-0.6B revision `e61197ed45024b0ed8a2d74b80b4d909f1255473`.

```toml
[recall]
semantic_timeout_ms = 3000

[models.reranker]
enabled = true
profile = "instinct-2b-int8"
model = "C:/ledger/models/instinct-base"
adapter = "C:/ledger/models/instinct-2b/adapter-24l-e2.safetensors"

[models.reminder]
enabled = false
model = ""
adapter = ""
```

`models.reminder.enabled = false` disables saving prompts from the decision model, reminder adapter, semantic library and word list. Automatic recall and manual memory tools remain available. Omitting the switch leaves reminders off (a temporary default while false reminders are investigated). To restore the reminder model, set `enabled = true` in that section and point `model` at the Qwen3 base and `adapter` at the `models/keep-lora` directory.

Use `instinct-2b-bf16` for a service memory budget around 6 GiB. The INT8 profile targets 4 GiB cards. It uses per-output-channel weight quantization, BF16 activations and up to four pairs per batch. BF16 uses up to twelve pairs. Both keep vocabulary tables in host RAM and compute only two output logits. Very long pairs can reduce the batch size. A 500-character query over 12 long candidates took 2.55 seconds on the 4060 Laptop in a stress test. The example increases the wait in this installation only.

After saving, restart the service with `agents-memory-ledger service stop` and `agents-memory-ledger service start`. Check `agents-memory-ledger status` for `judge_loaded`, the selected `judge_profile`, and `reminder_loaded` if configured. Allow time for a cold start. Run `agents-memory-ledger doctor` to check the service. If the judge cannot load, semantic search can still run and the status will say the judge is unavailable. A missing or incompatible reminder falls back to the reminder library.

To roll back, restore the previous sections and restart. The standard setup uses `profile = "standard"`, the original Qwen3 base as `models.reranker.model`, and `models/recall-lora/adapter.safetensors` as its adapter. Restore the prior timeout as well. No database conversion is needed.

## Provenance and limitations

[Training depth, precision and HTTP service measurements (Chinese)](EVALUATION.zh-CN.md)

`adapter-24l-e2.safetensors` is the second epoch of the 24-layer recall run. Its SHA-256 is `3947ae4f25ac403316082b3ba9521a5969d6bf2954dc83f7c2701550b91b2fa2`. LoRA covers the gate, up and down projections of every MLP, with 9,437,184 trainable parameters and a learning rate of 0.00005. On a 4060 Laptop, the INT8 profile retrieved a target on 121 of 135 positive development queries, with 8 unrelated bodies overall, one disturbed empty query and a legacy cross-entropy of 0.018465. An independent blind evaluation has since been run: on 2026-12-16 it passed the held-out recall acceptance set R-A1 ([results, 中文](../../results/recall-acceptance-20261216/README.md)).

`adapter.safetensors` is the second epoch of the last-four-layer run. SHA-256 is `6361115acd4a3f687d7158697afdea4ff852384edccabf0d5e998d6b7597893d`. LoRA covers MLP gate, up and down projections in blocks 20–23 with rank and alpha 16. Its 1,572,864 trainable parameters were fitted on 29,265 development training pairs per epoch with AdamW at 0.0001 and an effective batch of 16. The adapter uses Ledger's own tensor names and scale 1. The upstream base is distributed separately under Apache-2.0.

On 135 positive development queries, the standard judge retrieved a target in 119 cases, with 25 unrelated bodies across the full set and 10 disturbed empty queries. Four-layer BF16 yielded 119, 12 and 3 respectively. INT8 yielded 118, 13 and 3. Their legacy cross-entropies of 0.023955 and 0.023680 exceed the prior 0.022137 limit. This remains an opt-in candidate. Generalization to unseen histories and downstream answer quality are unverified.

The complete INT8 service on an 8 GiB 4060 Laptop peaked at approximately 3,165 MiB of sampled dedicated GPU memory. Physical 4 GiB cards, other desktop loads and GPUs without native BF16 still need testing. The standard profile remains available on those systems.
