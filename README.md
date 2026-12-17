# Agents’ Memory Ledger

**English** | [简体中文](README.zh-CN.md)

**Local long-term memory for AI coding agents: it remembers what you told it, doesn't feed your agents outdated rules, follows you from one agent to the next — and hands over only the few facts that actually matter.**

Most setups either paste an ever-growing `MEMORY.md` / `CLAUDE.md` or a whole Markdown vault into every prompt, or retrieve the five nearest notes whether they help or not. Ledger keeps curated, versioned facts in one local SQLite store. Before each turn, a small local sidecar (**BGE-M3** + **Instinct 2B INT8** for recall and **Qwen3-Reranker-0.6B** for save reminders, each with a bundled LoRA) decides which facts are worth the model's attention — and says nothing when none are.

[Recommended Full Install (`-Full`)](#install-recommended-full-semantic--dual-lora) · [Public Benchmarks & 120K Code Stress Test](#benchmarks--resource-footprint) · [Client Support (7 Agents)](#client-support) · [Try It in a Fresh Chat](#try-it-in-a-fresh-chat) · [Download ZIP](https://github.com/liwangcc/agents-memory-ledger/archive/refs/heads/main.zip)

![Agents' Memory Ledger public benchmarks (LoCoMo 10-conv, LongMemEval-S) and 120K real-code anti-poisoning comparison](docs/images/public-benchmarks-comparison.en.svg)

---

## Why Ledger?

### It doesn't clutter the context

Pushed memory is paid for on every turn, and what gets recalled is, by construction, whatever *looks* relevant: the most convincing kind of distraction.

- On the third-party retrieval precision benchmark [PrecisionMemBench](#2-third-party-retrieval-precision-precisionmembench) (one irrelevant extra memory fails a case), Ledger places second of 13 systems: **54/77** single-turn and **5/12** session (0.6B profile; the default 2B profile 50/77 and 4/12), behind only the benchmark author's own system. Hindsight scores 11/77, Mem0 and Zep 9/77, all three 0 on session turns. Over the 77 cases Hindsight returned **1,013** memories it should not have; Ledger 16. (Measured locally, not official leaderboard scores.)

On the full 10-conversation LoCoMo, with one reader for every stack and noise counted in tokens:

- Default Ledger (2B profile) carries **15%–20%** of the peers' non-evidence text (40 tokens per evidence question vs 204–262); the 0.6B profile carries **49%–63%** (129 tokens).
- When it isn't sure, it stays quiet. On the 30 LongMemEval-S questions that should be refused, Ledger injected **nothing at all on 23** (0.6B profile: 12). Every peer sent five facts on all 30.

### It doesn't poison the code

A memory that looks right but isn't — a sibling module's config, a rule that has since changed — is worse than no memory. In a 120K-token real-codebase stress test (30 tasks, DeepSeek `xhigh`), the tasks that ended with poisoned rules written into code were **3** with Ledger, 6 with Hindsight-local and 9 with an Obsidian MOC; Ledger passed **20 / 30** (Hindsight-local 19, Obsidian 17, no memory 14, gold-facts-only ceiling 25).

When a rule changes, Ledger edits the fact in place and keeps its version history, so the model is handed the rule that is current — not two conflicting versions to guess between.

### It follows you across chats, agents and hardware

- **Across chats and languages:** tell Claude Code that regression tests need a separate database, and in a fresh chat about testing — phrased differently, even in another language — Ledger recalls that rule before the first answer.
- **Across agents:** Codex, Claude Code, Hermes, Antigravity, OpenCode, DeepSeek Harness and ZCode share one local service and store. Change a deadline in Hermes and Codex gets the correction on its next tool return; stale writes are rejected by optimistic locking (`rev`).
- **Across hardware, fully local:** CPU-only semantic recall with BGE-M3; [Instinct 2B INT8](models/instinct-2b/README.md) recall + 0.6B reminder by default on RTX 30-series or newer NVIDIA GPUs with 4 GB or more (~3.1 GiB peak VRAM measured on a 4060 Laptop); the 0.6B dual-LoRA stack on older NVIDIA GPUs (~2.4–2.5 GiB VRAM); BF16 at about 6 GiB.

### The trade-off, stated up front

Ledger would rather say less than say something wrong. On answer-only leaderboards, where filling every slot pays, that costs a few points: default Ledger (2B profile) scores 39.66 word F1 on LoCoMo (0.6B profile 41.06), Hindsight-local 43.40. Filled to the same five facts as the peers, Ledger scores 43.6–44.1, in the same band as the strongest peer, and still sends the highest share of evidence of any stack that sends five (23%–24% of body tokens vs 17%–22%). [Full tables](#benchmarks--resource-footprint).

### "Won't stronger models just sort it out?"

A stronger model reasons better, but it cannot reason its way to information that isn't in its context — such as which of two conflicting rules is the current one. And no product puts a user's entire history into every prompt: something always chooses what goes in. The only questions are who chooses, and how well. Ledger lets a small local model choose, so the expensive one only reads what made the cut.

---

## Benchmarks & Resource Footprint

### 1. Public Memory Benchmarks (Full 10-Conv LoCoMo + LongMemEval-S) & 120K Real-Code Anti-Poisoning

Measured with fully local memory stacks and a **DeepSeek** reader across two independent full evaluations:

#### A. Full Public Conversational Memory: LoCoMo (10 Convs, 1,986 Qs) + LongMemEval-S (102 Qs)

Identical dated text chunks, one reader for every row (`deepseek-v4.1-flash-1214`, `temperature=0`), at most 5 bodies per question. Ledger's three recall tiers were retrieved on one RTX 3080 from the same commit; the peers' retrieval is the archived December 12 run. The peers always send 5 bodies, while Ledger's gate sends fewer, or none, when it is unsure, so Ledger is listed both ways: its default gate, and filled to 5 like the peers (its own picks first, empty slots filled from the archived BGE-M3 cosine top 5). Method, receipts and reproduction: [`results/cross-local-2b-20261216/README.md`](results/cross-local-2b-20261216/README.md).

| Local stack | Placement | LoCoMo Word F1 | Evidence in body (/1,527) | Evidence share of body tokens | Noise tokens / evidence Q | Avg body tokens / Q | Adv. abstain (/446) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Ledger 2B INT8** | filled to 5 | 44.08 | 1,242 | 24.03% | 205.7 | 262.0 | 426 |
| **Ledger 2B BF16** | filled to 5 | 44.02 | 1,240 | 24.00% | 205.6 | 261.8 | 427 |
| **Ledger 0.6B** | filled to 5 | 43.63 | 1,258 | 22.97% | 221.1 | 282.2 | 429 |
| Hindsight-local (`hs-rerank-1`) | always 5 | 43.40 | 1,265 | 20.61% | 261.7 | 326.5 | 426 |
| Mem0-plus (`fastembed+BM25+spaCy`) | always 5 | 40.67 | 1,158 | 19.95% | 244.1 | 300.9 | 431 |
| Mem0 / BGE-M3 Top-5 | always 5 | 39.44 | 1,112 | 21.74% | 203.7 | 252.7 | 425 |
| Claude-Mem | always 5 | 34.51 | 926 | 16.55% | 234.1 | 279.3 | 432 |
| **Ledger 0.6B** | default gate | 41.06 | 1,169 | 31.80% | 129.2 | 185.9 | 434 |
| **Ledger 2B BF16** | default gate | 39.54 | 1,018 | 57.04% | 39.0 | 78.3 | 423 |
| **Ledger 2B INT8** | default gate | 39.66 | 1,024 | 56.65% | 40.1 | 79.9 | 423 |

| LongMemEval-S (102 Qs), default placement | Update judged correct (/72) | Abstention judged correct (/30) | Abstain Qs with no body (/30) |
|---|---:|---:|---:|
| **Ledger 0.6B** | 49 | 29 | 12 |
| **Ledger 2B BF16** | 49 | 29 | 23 |
| **Ledger 2B INT8** | 48 | 29 | 23 |
| Hindsight-local | 53 | 30 | 0 |
| Mem0-plus | 54 | 29 | 0 |
| Mem0 | 54 | 30 | 0 |
| Claude-Mem | 54 | 29 | 0 |

- Word F1 is the mean word-level F1 over the 1,540 answerable questions (0–100). Evidence share and noise are counted in tokens on the 1,527 evidence questions; noise is body text that is not labeled evidence. Counted by facts instead of tokens, Hindsight-local's evidence share is 19.29% and filled Ledger's 18.6%–18.9%.
- With an empty body the reader abstains every time, so on this benchmark the tokens the gate saves are paid for in F1. The filled rows are Ledger's picks without the gate; the empty slots follow BGE-M3 order, an offline counterfactual rather than a product mode. LongMemEval-S was not filled.
- The previous run (December 12, retired reader snapshot `1017`, with upstream F1 and a per-query CSV) is in [`results/full-local/README.md`](results/full-local/README.md). The two runs are not directly comparable: the newer reader abstains more on every row.

#### B. 120K Real-Codebase Anti-Poisoning Stress Test (30 Tasks × 5 Arms = 150 DeepSeek `xhigh` Runs)

Clean single-turn chat benchmarks rarely penalize stuffing 5 noisy facts into every turn. To test real coding-agent pressure, Gemini, Claude, and GPT co-authored **30 real multi-file engineering tasks (100.6K–121.7K tokens each, dual-tokenizer verified)** drawn from two pinned real codebases ([`mathagent@61c9e75`](https://github.com/liwangcc/mathagent) and this repo `7a9f6a1`) against a **60-fact shared engineering bank** with sibling-module and deprecated-rule distractors (12 `must_apply` / 12 `poison_reject` / 6 `clean_abstain`), executed via Hermes CLI (`--reasoning xhigh`). Full suite, materials, verifier, runner, and all 150 receipts: [`results/long-code-stress-20261212/`](results/long-code-stress-20261212/) · [Report](results/long-code-stress-20261212/STRESS-30-REPORT.md) · [Download Bundle ZIP](results/long-code-stress-20261212/long-code-stress-20261212.zip).

| Arm (30 tasks, 100K–122K real code/task) | **Passed (`/30`)** | Must-Apply (`/12`) | **Poison-Clean (`/12`)** | **Pure-Code Abstain (`/6`)** | **Code-Poisoned Tasks** | **Retrieval SNR *(gold/noise)*** | Avg Input Tokens | Total Input (30 tasks) | Tool Calls | P50 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *`oracle` (gold-only ceiling)* | *25 / 30* | *10 / 12* | *12 / 12* | *6 / 6* | *0* | *∞* | *122,845* | *3.69 M* | *0* | *131.7 s* |
| **Ledger Dual-LoRA (Push)** | **20 / 30 (#1)** | **6 / 12** | **10 / 12 (#1)** | **6 / 6 (100%)** | **3 *(only 2 from memory)*** | **0.783 *(18 / 23)*** | **122,908 *(+140)*** | **3.69 M** | **0** | 184.4 s |
| Hindsight-local (stuff-5 Push) | 19 / 30 | 6 / 12 | 9 / 12 | 5 / 6 | **6** *(30/30 poisoned)* | 0.163 *(21 / 129)* | 123,182 *(+414)* | 3.70 M | 0 | 173.9 s |
| Obsidian 60-note MOC (Pull) | 17 / 30 | 7 / 12 | **7 / 12** | 5 / 6 | **9** | — | **455,784 *(+333K)*** | **13.67 M** | **132** | **195.0 s** |
| *`none` (No-Memory baseline)* | *14 / 30* | *0 / 12* | *12 / 12* | *6 / 6* | *0* | *—* | *122,768* | *3.68 M* | *0* | *107.6 s* |

- **High-SNR beats stuff-5 recall under 120K real code pressure:** Hindsight-local found 3 more target bundles in retrieval (`13/13` vs `10/13`), yet injected poison on **30/30** tasks (`129` noise facts vs Ledger's `23`, a **4.8× SNR gap**). That injected clutter poisoned DeepSeek into writing sibling/deprecated rules into code on 4 `must_apply` tasks (`g_t01`, `g_t02`, `g_t03`, `o_t02`) plus `poison_reject`/`clean_abstain` tasks — flipping the end-to-end winner to **Ledger (`20/30` vs `19/30`)**.
- **Obsidian 60-note MOC collapses at 120K repo scale:** lowest pass rate (`17/30`), **9** code-poisoned tasks, **132** extra tool round-trips, and **13.67M total input tokens** (**+10.0M extra tokens burned across 30 tasks — 2,378× more net memory overhead than Ledger**).

---

### 2. Third-party retrieval precision: PrecisionMemBench

[PrecisionMemBench](https://github.com/tenurehq/precisionmembench) ([paper](https://arxiv.org/abs/2605.11325), MIT) scores only which memories a system returns: a case passes only with exactly the allowed set, so one irrelevant extra, or one missing memory, fails it. No answering model is involved, so it measures how precise the delivered context is. 77 single-turn cases, plus 12 session turns that test whether drifting conversation drags noise in.

| System | Single-turn passed (/77) | Active retrieval passes | Mean precision | Session (/12) | Extras returned over 77 cases |
|---|---:|---:|---:|---:|---:|
| Tenure (benchmark author) | 77 | 43 | 1.000 | 12 | 0 |
| **Ledger 0.6B** | **54** | **28** | **0.625** | **5** | **16** |
| **Ledger 2B INT8 (default)** | **50** | **26** | **0.549** | **4** | **15** |
| open-knowledge-format | 36 | 18 | 0.469 | 2 | 96 |
| yourmemory | 21 | 0 | 0.169 | 0 | — |
| Hindsight | 11 | 0 | 0.066 | 0 | 1,013 |
| Mem0 / Zep | 9 / 9 | 0 | 0.055 / 0.062 | 0 | — |

- Both Ledger profiles place second of 13 systems, behind only Tenure, whose author wrote the benchmark around Tenure's own memory model; its perfect score is not a like-for-like comparison.
- Peer numbers are the baseline reports committed in the benchmark repository. Ledger's were measured locally on an RTX 4060 Laptop, and a repeat run returned identical results case by case. **These are not official leaderboard scores** ([submission PR #23](https://github.com/tenurehq/precisionMemBench/pull/23)). Ledger's misses are mostly omissions (0.6B: 26 missing, 16 extra), plus the benchmark's scope and memory-type concepts, which Ledger does not have. Method, checks and limits: [`results/precisionmembench-20261217/README.md`](results/precisionmembench-20261217/README.md).
- On this all-English, alias-heavy set the 0.6B profile beats 2B on every measure and is about 3.5× faster; 2B's edge is on the mixed Chinese/English R-A1 acceptance set (fewer wrong bodies and empty-query misfires).

---

### 3. Bundled `keep-lora` (save-reminder LoRA) on unseen holdout sets

[`models/keep-lora`](models/keep-lora/) runs on the `Qwen3-Reranker-0.6B` base (shared with recall in the 0.6B profile, loaded on its own beside the default 2B profile; ~50 ms/message on CUDA) to decide whether a user message states something worth saving. **Save reminders are temporarily off by default while false reminders are investigated** (`install.ps1 -Full` also turns them off in existing installs); to try them, run `agents-memory-ledger config --set models.reminder.enabled true` and restart the service. Earlier acceptance numbers:

| Benchmark (100 unseen messages: 50 to keep, 50 ordinary) | Method | Reminded on keep (/50) | False reminders (/50) |
|---|---|---:|---:|
| **K-A5** (general unseen holdout) | Built-in reference library + word list | 29 / 50 | 14 / 50 |
| **K-A5** (general unseen holdout) | **Bundled `keep-lora` (0.6B, local CUDA)** | **50 / 50** | **3 / 50** |
| **K-A6** (every message contains a trigger word like *"remember"*) | Word list alone | 50 / 50 | 50 / 50 |
| **K-A6** (every message contains a trigger word) | **Bundled `keep-lora` (0.6B, local CUDA)** | **49 / 50** | **2 / 50** |

Full training & acceptance logs: [`docs/TRAINING-RESULTS.md`](docs/TRAINING-RESULTS.md) (中文).

---

## Install (Recommended: Full Semantic + Dual LoRA)

> [!IMPORTANT]
> **Instructions for AI Agents installing Ledger for a user:**
> Do **not** stop after lexical-only `agents-memory-ledger setup` unless the user explicitly asks for lexical-only mode.
> 1. Check the GPU: `nvidia-smi --query-gpu=compute_cap,memory.total --format=csv` gives its compute capability and VRAM.
> 2. **CUDA GPU with compute capability ≥ 8.0 (RTX 30-series or newer) and ≥ 4 GB VRAM:** install the **default full stack** below (`bge-m3` + pinned Instinct 2B base `srpone/zoowork-instinct-reranker-2b` + bundled `models/instinct-2b/adapter-24l-e2.safetensors`, profile `instinct-2b-int8`; the reminder uses pinned `Qwen3-Reranker-0.6B` + bundled `models/keep-lora`). Install the cu128 PyTorch build.
>    **Older NVIDIA GPU (compute capability < 8.0, no native BF16):** install the 0.6B stack (`bge-m3` + `Qwen3-Reranker-0.6B` + `models/recall-lora/adapter.safetensors` + `models/keep-lora`).
> 3. **CPU-only / Apple Silicon (no CUDA):** install **`bge-m3` semantic retrieval** (`--semantic-python` + `--embedding-model`, without `--reranker-model`; on Apple Silicon set `SEMANTIC_DEVICE=mps`).
> 4. **Mandatory verification before reporting success:** run `agents-memory-ledger status` and `agents-memory-ledger doctor`.
>    - Full CUDA install is complete only when `semantic.enabled == true`, `semantic.state == "ready"`, and `semantic.judge_loaded == true`; the 2B profile also needs `semantic.judge_profile == "instinct-2b-int8"`. Save reminders are temporarily off by default, so `semantic.reminder_loaded == false` is expected.
>    - CPU/MPS semantic install is complete only when `semantic.enabled == true` and `semantic.state == "ready"`.
>    - If `semantic.enabled == false`, explicitly tell the user Ledger is running in **lexical-only fallback mode**, not full mode.

### Hardware guide

| Hardware | Recommended stack | Typical recall latency | RAM / VRAM |
|---|---|---|---|
| **NVIDIA RTX 30-series or newer (≥4 GB VRAM, e.g. RTX 3060 / 4060 / laptop GPU)** | **Default full stack**: `bge-m3` + Instinct 2B INT8 + `adapter-24l-e2` for recall; `Qwen3-Reranker-0.6B` + `keep-lora` for reminders | 4060 Laptop p50 ~0.6 s, p95 ~0.9 s | ~3.1 GiB peak VRAM on a 4060 Laptop |
| **Older NVIDIA GPU (GTX 16 / RTX 20-series, ≥4 GB)** | **0.6B stack**: `bge-m3` + `Qwen3-Reranker-0.6B` + `recall-lora` + `keep-lora` | ~140–300 ms | ~264 MiB RAM + ~2.4–2.5 GiB VRAM |
| **CPU-only or integrated GPU (no CUDA)** | **Semantic embedding**: `bge-m3` (skip reranker on CPU) | ~0.4–2.5 s (auto-calibrated by `setup`) | ~200 MiB–2 GiB RAM |
| **Apple Silicon (MPS)** | `bge-m3` (+ optional reranker with `SEMANTIC_DEVICE=mps`; macOS full verification pending) | ~0.2–0.3 s (predecessor M-series receipt) | Unified memory |
| **No-model fallback** | Lexical-only (skips paraphrases & cross-lingual recall) | ~15 ms | ~90 MiB RAM |

### One-command full install on Windows PowerShell (recommended)

Requires **Python 3.11+**. Clone or extract the ZIP, then run **`install.ps1 -Full`**. It installs the Ledger CLI, detects CUDA vs. CPU, creates a dedicated `model-venv`, installs PyTorch + runtime packages, downloads `BAAI/bge-m3` (+ pinned Instinct 2B and `Qwen3-Reranker-0.6B` on RTX 30-series or newer, only the 0.6B on older NVIDIA GPUs; `-Standard` forces the 0.6B), copies the bundled LoRAs into `%LOCALAPPDATA%\AgentsMemoryLedger\models`, runs `setup`, and verifies `status`:

```powershell
git clone https://github.com/liwangcc/agents-memory-ledger.git
cd agents-memory-ledger
powershell -ExecutionPolicy Bypass -File installers/windows/install.ps1 -Full
# Mainland China Hugging Face mirror:
# powershell -ExecutionPolicy Bypass -File installers/windows/install.ps1 -Full -HfMirror
```

Then **open a new terminal** and run `agents-memory-ledger doctor` to finish any client-specific hook steps (e.g. trusting hooks in Codex `/hooks`).

<details>
<summary><strong>Manual 3-step install (custom Python environment, existing model paths, or Linux/WSL/macOS)</strong></summary>

*(Linux / WSL / macOS CLI steps: see [docs/INSTALL.md](docs/INSTALL.md).)*

**Step 1: Install the Ledger CLI only**

```powershell
powershell -ExecutionPolicy Bypass -File installers/windows/install.ps1
```

Open a new terminal and `cd` back into `agents-memory-ledger`.

**Step 2: Create the model Python environment & download base models**

The LoRA weights (`models/instinct-2b/adapter-24l-e2.safetensors`, `models/recall-lora/adapter.safetensors` and `models/keep-lora/`) are bundled in this repository (`peft` is **not** required):

```powershell
python -m venv .model-venv
.\.model-venv\Scripts\python -m pip install --upgrade pip
# RTX 30-series or newer (the 2B profile was measured on cu128):
.\.model-venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
# (Older NVIDIA GPUs: cu124)
# (Or CPU-only: .\.model-venv\Scripts\python -m pip install torch)
.\.model-venv\Scripts\python -m pip install transformers safetensors sentence-transformers huggingface_hub

# Mainland China mirror if needed: $env:HF_ENDPOINT = "https://hf-mirror.com"
.\.model-venv\Scripts\hf download BAAI/bge-m3 --local-dir .\models\bge-m3
.\.model-venv\Scripts\hf download Qwen/Qwen3-Reranker-0.6B --revision e61197ed45024b0ed8a2d74b80b4d909f1255473 --local-dir .\models\qwen3-base
# RTX 30-series or newer, also the 2B base:
.\.model-venv\Scripts\hf download srpone/zoowork-instinct-reranker-2b --revision 37e8252adbae8b5c3cf41d8195a031f5d2da0398 --local-dir .\models\instinct-base
```

**Step 3: Initialize Ledger + full dual-LoRA stack + agent adapters**

```powershell
# RTX 30-series or newer (default full stack, 2B INT8):
agents-memory-ledger setup `
  --semantic-python (Resolve-Path .\.model-venv\Scripts\python.exe).Path `
  --embedding-model (Resolve-Path .\models\bge-m3).Path `
  --reranker-profile instinct-2b-int8 `
  --reranker-model (Resolve-Path .\models\instinct-base).Path `
  --reranker-adapter (Resolve-Path .\models\instinct-2b\adapter-24l-e2.safetensors).Path `
  --reminder-model (Resolve-Path .\models\qwen3-base).Path `
  --reminder-adapter (Resolve-Path .\models\keep-lora).Path

# Older NVIDIA GPU (0.6B dual-LoRA stack):
agents-memory-ledger setup `
  --semantic-python (Resolve-Path .\.model-venv\Scripts\python.exe).Path `
  --embedding-model (Resolve-Path .\models\bge-m3).Path `
  --reranker-model (Resolve-Path .\models\qwen3-base).Path `
  --reranker-adapter (Resolve-Path .\models\recall-lora\adapter.safetensors).Path `
  --reminder-adapter (Resolve-Path .\models\keep-lora).Path

# Without CUDA GPU (CPU-only semantic recall):
agents-memory-ledger setup `
  --semantic-python (Resolve-Path .\.model-venv\Scripts\python.exe).Path `
  --embedding-model (Resolve-Path .\models\bge-m3).Path
```

Verify with `agents-memory-ledger status` and `agents-memory-ledger doctor` (`"enabled": true`, `"state": "ready"`, and `"judge_loaded": true`; with the 2B profile `"judge_profile": "instinct-2b-int8"`; save reminders are temporarily off, so `"reminder_loaded": false` is expected).

</details>

<details>
<summary><strong>Fallback: Lexical-only install (no models / no GPU — not recommended for daily use)</strong></summary>

Pure lexical mode requires neither PyTorch nor model downloads (~98 MiB RAM), but without semantic recall it misses cross-lingual and paraphrased queries. Use it only for quick smoke testing or constrained environments:

```powershell
agents-memory-ledger setup
agents-memory-ledger doctor
```

You can upgrade to the full semantic stack at any time by re-running Step 2 and Step 3 above; your existing fact store is preserved untouched.

</details>

### Turn off each client's built-in memory

Running a client's built-in memory beside Ledger splits facts across two stores:
- **Hermes:** migrate `MEMORY.md` and `USER.md` into Ledger, then run `hermes config set memory.memory_enabled false` and `hermes config set memory.user_profile_enabled false`.
- **Codex:** set `memories = false` under `[features]` in `config.toml`.
- **Claude Code:** turn off auto memory in `/memory`, or set `"autoMemoryEnabled": false` in `settings.json`.
- **Other clients:** disable built-in memory as well. `agents install` and `doctor` warn when Codex's or Hermes' built-in memory is still active. [Details (中文)](docs/USER-GUIDE.md#只留一套记忆)

---

## Client support

Tested **Windows** integrations. Registering an MCP server alone enables on-demand tools, not automatic pre-turn recall or in-turn corrections.

| Client / install name | Finish connecting | Automatic recall / in-turn corrections | Rewrite and delete approvals |
|---|---|---|---|
| **Codex** / `codex` | Restart and trust the hooks under `/hooks`. | Both tested | Native accept/decline; full access can skip the prompt with the trusted `PreToolUse` hook. |
| **Claude Code** 2.1.322 / `claude-code` | Restart after installing hooks. For on-demand save/search, also run the `claude mcp add` command printed under `next`. | Both tested; hooks ship with installer | Auto mode verified end-to-end; Ledger honors Claude’s approval for each edit/deletion. |
| **Hermes** / `hermes` | Merge generated `agents_memory_ledger` into `mcp_servers` in `config.yaml`, run `hermes config set memory.provider agents-memory-ledger`, restart. | Both tested | Native yes/no; provider can skip prompt in supported automatic mode. |
| **Antigravity** / `antigravity` | Run `agents-memory-ledger agents install antigravity` explicitly (not auto-installed to avoid touching shared `~/.gemini`), then restart. | Both tested (`PreInvocation` hook + MCP) | Local Windows dialog by default; opt in to unasked mode via `approvals.unasked_agents = ["antigravity"]` in `memory.toml`. |
| **OpenCode** 2.4.3 terminal / `opencode` | Restart after installation. Plugin registers MCP without editing `opencode.json`. | Both tested in terminal | Native permission prompt (`--auto` can skip; explicit deny rules still apply). |
| **DeepSeek Harness** 0.2.2-rc.5 Web / `dsh` | Copy generated `dsh-cordis-patch.yml` entries into `cordis.patch.yml`; restart. | Both tested in Web (subagents untested) | Native approval card with preview; full permission can skip. |
| **ZCode CLI** / `zcode` | Install hooks, run `/reload` or start a new task; add stdio MCP server (`-m agents_memory_ledger.adapters.mcp --agent zcode`). | Both tested in CLI | Select **Yes** in ordinary mode; Autonomous/Full access auto-allows with trusted `PreToolUse` hook. |
| **WorkBuddy** 5.11.3 desktop / MCP only | Connect stdio MCP server manually (no dedicated adapter). | Neither; call `recall` explicitly | Local Windows confirmation dialog. |

For custom profiles and Hermes Python version notes, see [adapter notes (中文)](docs/AGENT-ADAPTERS.md) and [compatibility notes (中文)](docs/INTERACTION-COMPATIBILITY.md).

---

## Try it in a fresh chat

1. In a connected client, say: **“Save this in Ledger: the Grey Birch study group uses blue sticky notes for vocabulary.”** Wait for confirmation.
2. Open a **brand-new chat** and ask in a different phrasing (or another language): **“灰桦学习小组背单词用什么颜色的便签？”** (or **“What color sticky notes does Grey Birch use?”**). With full semantic recall enabled, it answers **blue** without seeing the first chat.
3. Ask the same question in another connected client to see cross-agent sharing in action.

Open the local dashboard anytime with `agents-memory-ledger ui`.

![Local Ledger dashboard connected to an isolated test store](docs/images/ledger-ui.png)

---

## Architecture & Data Guarantees

- **One machine, one user:** clients share a loopback HTTP service. Database, embeddings, and both LoRAs stay 100% local (only recalled fact text is sent to your chat model). Do not expose the service port publicly.
- **Optimistic locking (`rev`), not last-write-wins:** every rewrite/delete names the revision it read (`expect`) and is re-checked inside a SQLite `BEGIN IMMEDIATE` transaction after approval. Stale windows cannot silently overwrite newer facts.
- **Selective recall & clean boundaries:** skips greetings, recognized background events, and repeated input within a turn. Recalled text is explicitly labeled as data, not instructions.
- **Bounded CUDA 2-hop contextual recall:** when the local CUDA judge is active and Hop-1 recalls facts with room left under the cap, rare non-hub lexical clues from the top-2 recalled facts pull up to 6 unvisited candidates (from a `facts_version()`-cached in-memory index) and verify them with the same local `recall-lora` against `query + [Already recalled]` at `strict ≥ 3.0`. Fail-safe on timeout/error (never degrades Hop-1), zero overhead on CPU/lexical/silent turns, and toggleable via `[engine] semantic_two_hop = false`.
- **Editable fact files + long document pointers:** facts ≤500 chars stay crisp in recall; longer references live in attached `.md` files so they never bloat prompts.

---

## Further reading & development

- [Recall LoRA (`models/recall-lora`)](models/recall-lora/) · [Reminder LoRA (`models/keep-lora`)](models/keep-lora/) · [Full Benchmarks](benchmarks/README.en.md) · [Training Results (中文)](docs/TRAINING-RESULTS.md)
- [Optional Instinct 2B CUDA profiles, BF16 and INT8](models/instinct-2b/README.md)
- [Installation (中文)](docs/INSTALL.md) · [User Guide (中文)](docs/USER-GUIDE.md) · [Agent Adapters (中文)](docs/AGENT-ADAPTERS.md) · [Troubleshooting (中文)](docs/TROUBLESHOOTING.md) · [Backend Audit (中文)](docs/BACKEND-AUDIT-2026-12-11.md) · [Architecture (中文)](docs/ARCHITECTURE.md) · [Roadmap (中文)](docs/ROADMAP.md)

There is no PyPI release yet. To install into an existing virtual environment: `python -m pip install ".[mcp]"`. For development and tests (isolated temporary stores, no personal memory or credentials):

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

[MIT License](LICENSE) · [Third-party notices](NOTICE)
