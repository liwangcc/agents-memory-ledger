# Agents’ Memory Ledger

**English** | [简体中文](README.zh-CN.md)

**Measured, low-noise local long-term memory shared across AI coding agents.**

Instead of dumping an entire `MEMORY.md` or Obsidian Markdown folder into every prompt, Ledger keeps curated, versioned facts in one local SQLite store. Before each turn, a lightweight local sidecar (**BGE-M3** + one shared **Qwen3-Reranker-0.6B** base running two bundled 9 MB LoRAs for recall judging and save reminders) injects only relevant facts — and stays silent on small talk.

[Recommended Full Install](#install-recommended-full-semantic--dual-lora) · [Hardware & Resource Footprint](#benchmarks--resource-footprint) · [Client Support (7 Agents)](#client-support) · [Try It in a Fresh Chat](#try-it-in-a-fresh-chat) · [Download ZIP](https://github.com/liwangcc/agents-memory-ledger/archive/refs/heads/main.zip)

---

## Why Ledger?

| Problem | How Ledger solves it |
|---|---|
| **One agent, many chats** | Tell Claude Code that regression tests need a separate database. In a fresh chat about testing, Ledger recalls that rule before the first answer — even when phrased differently or in another language. When rules change, edit the fact in place with version history instead of piling up conflicting notes. |
| **Multiple agents on one machine** | Codex, Claude Code, Hermes, Antigravity, OpenCode, DeepSeek Harness, and ZCode share one local loopback service and database. Change a deadline in Hermes and Codex receives an in-turn correction on its next tool return; stale writes are rejected by optimistic locking (`rev`). |
| **Markdown / naive RAG noise** | Every component is benchmarked on public synthetic and holdout suites: cross-lingual semantic retrieval + LoRA reranking + LoRA save-reminder gating keep recall accurate while cutting non-target clutter. |
| **Local-first & modest footprint** | Runs completely locally. Full dual-LoRA stack uses **~231 MiB system RAM** (service + sidecar) and **~2.4–2.6 GiB dedicated VRAM** — comfortable on an RTX 3060, laptop GPU, or 4 GB GPU. CPU-only semantic mode is also supported. |

---

## Benchmarks & Resource Footprint

### 1. Live Ledger 0.1.0 comparison: why you should install the full stack

Measured directly on Ledger `0.1.0` in isolated temporary stores using the bundled 100% synthetic paraphrase, cross-lingual (EN↔ZH), and distractor suite ([`benchmarks/synthetic-semantic.json`](benchmarks/synthetic-semantic.json): 12 fictional facts, 16 paraphrased/cross-lingual positive queries, 8 negative/distractor queries, 3 repeats = 72 queries, Windows + RTX 4060 Laptop GPU):

| Mode | Hit@5 (16 queries) | Non-target facts shown | False positives (8 negatives) | Warm P50 / P95 | System RAM (service + sidecar) | Dedicated VRAM |
|---|---:|---:|---:|---:|---:|---:|
| Lexical-only (no models) | 4 / 16 (25%) | 2 | 2 / 8 | 13.9 / 29.9 ms | 92 MiB | 0 |
| BGE-M3 embedding only | 8 / 16 (50%) | 4 | 3 / 8 | 49.2 / 72.5 ms | 186 MiB | 1.21 GiB |
| **Full stack (`bge-m3` + `Qwen3-Reranker-0.6B` + `recall-lora` + `keep-lora`)** | **11 / 16 (69%)** | **2** | **2 / 8** | **135.5 / 160.4 ms** | **231 MiB** | **2.37 GiB** |

- **Lexical-only misses 75%** of paraphrased and cross-lingual queries (`4/16`).
- **BGE-M3 alone** doubles recall (`8/16`), while adding raw embedding noise (`4` non-target facts).
- **Full dual-LoRA stack** boosts recall to **2.75× lexical (`11/16`)**, cuts non-target facts back in half (`4 → 2`), and runs at **135.5 ms P50** in **231 MiB RAM + 2.37 GiB VRAM** (peaks around **2.51 GiB** on larger batches; see [`results/round-v4.md`](results/round-v4.md)).
- Verifiable JSON receipts: [lexical](benchmarks/results/windows-semantic-bench-lexical.json) · [embedding-only](benchmarks/results/windows-semantic-bench-embedding.json) · [full stack](benchmarks/results/windows-semantic-bench-full.json).

### 2. Bundled `keep-lora` (save-reminder LoRA) on unseen holdout sets

[`models/keep-lora`](models/keep-lora/) shares the same `Qwen3-Reranker-0.6B` base (loaded once on CUDA, ~50 ms/message) to decide whether a user message states something worth saving:

| Benchmark (100 unseen messages: 50 to keep, 50 ordinary) | Method | Reminded on keep (/50) | False reminders (/50) |
|---|---|---:|---:|
| **K-A5** (general unseen holdout) | Built-in reference library + word list | 29 / 50 | 14 / 50 |
| **K-A5** (general unseen holdout) | **Bundled `keep-lora` (0.6B, local CUDA)** | **50 / 50** | **3 / 50** |
| **K-A6** (every message contains a trigger word like *"remember"*) | Word list alone | 50 / 50 | 50 / 50 |
| **K-A6** (every message contains a trigger word) | **Bundled `keep-lora` (0.6B, local CUDA)** | **49 / 50** | **2 / 50** |

Full training & acceptance logs: [`docs/TRAINING-RESULTS.md`](docs/TRAINING-RESULTS.md) (中文).

### 3. Historical 618-query recall benchmark (`recall-lora`)

In a predecessor experiment on 618 synthetic inputs (300 with a target; Hit@5 counts queries with a target in the top 5 full-text results; non-target counts total extra facts shown across all 618 inputs):

| Predecessor configuration | Hit@5 | Facts shown | Non-target facts | Noise rows | Confusion rows |
|---|---:|---:|---:|---:|---:|
| Holographic v0.31.4, no keywords | 206 / 300 | 1,139 | 915 | 142 | 45 |
| Holographic v0.31.4, same keywords (baseline) | 244 / 300 | 1,273 | 1,004 | 155 | 52 |
| Predecessor with stock Qwen3-Reranker-0.6B | 273 / 300 | 822 | 524 | 129 | 31 |
| Fine-tuned `recall-lora` + refitted coefficients | **276 / 300** | **673** | **365** | **122** | **31** |

The LoRA was trained on 27 synthetic stores (23,328 pairs) and held-out evaluated on 3 stores (2,592 pairs; AUC **0.9919 → 0.9976**). Changing only weights without refitting coefficients gave **272/300** and **263** non-target facts. These are historical retrieval benchmarks, not end-to-end chat answer accuracy. [Full measurements and reproduction notes (中文)](benchmarks/README.md) · [Original receipts](https://github.com/liwangcc/hermes-optimization/blob/9305d5112f2b461d1a4704db269a670638a56924/memory/recall-race/finetune/receipts/subset-618.txt).

---

## Install (Recommended: Full Semantic + Dual LoRA)

> [!IMPORTANT]
> **Instructions for AI Agents installing Ledger for a user:**
> Do **not** stop after lexical-only `agents-memory-ledger setup` unless the user explicitly asks for lexical-only mode.
> 1. Check whether the machine has an NVIDIA CUDA GPU (`nvidia-smi`, ≥4 GB VRAM covers the full stack at ~2.4–2.6 GiB peak).
> 2. **CUDA GPU available:** install the **full stack** below (`bge-m3` + pinned `Qwen3-Reranker-0.6B` + bundled `models/recall-lora/adapter.safetensors` + bundled `models/keep-lora`).
> 3. **CPU-only / Apple Silicon (no CUDA):** install **`bge-m3` semantic retrieval** (`--semantic-python` + `--embedding-model`, without `--reranker-model`; on Apple Silicon set `SEMANTIC_DEVICE=mps`).
> 4. **Mandatory verification before reporting success:** run `agents-memory-ledger status` and `agents-memory-ledger doctor`.
>    - Full CUDA install is complete only when `semantic.enabled == true`, `semantic.state == "ready"`, `semantic.judge_loaded == true`, and `semantic.reminder_loaded == true`.
>    - CPU/MPS semantic install is complete only when `semantic.enabled == true` and `semantic.state == "ready"`.
>    - If `semantic.enabled == false`, explicitly tell the user Ledger is running in **lexical-only fallback mode**, not full mode.

### Hardware guide

| Hardware | Recommended stack | Typical recall latency | RAM / VRAM |
|---|---|---|---|
| **NVIDIA GPU (≥4 GB VRAM, e.g. RTX 3060 / 4060 / laptop GPU)** | **Full stack**: `bge-m3` + `Qwen3-Reranker-0.6B` + `recall-lora` + `keep-lora` | ~135–300 ms | ~230 MiB RAM + ~2.4–2.6 GiB VRAM |
| **CPU-only or integrated GPU (no CUDA)** | **Semantic embedding**: `bge-m3` (skip reranker on CPU) | ~0.4–2.5 s (auto-calibrated by `setup`) | ~200 MiB–2 GiB RAM |
| **Apple Silicon (MPS)** | `bge-m3` (+ optional reranker with `SEMANTIC_DEVICE=mps`; macOS full verification pending) | ~0.2–0.3 s (predecessor M-series receipt) | Unified memory |
| **No-model fallback** | Lexical-only (skips paraphrases & cross-lingual recall) | ~15 ms | ~90 MiB RAM |

### Step 1: Install the Ledger CLI (Windows PowerShell)

Requires **Python 3.11+**. Clone or extract the ZIP, then run:

```powershell
git clone https://github.com/liwangcc/agents-memory-ledger.git
cd agents-memory-ledger
powershell -ExecutionPolicy Bypass -File installers/windows/install.ps1
```

**Open a new terminal** (so `agents-memory-ledger` is on your `PATH`), and `cd` back into the `agents-memory-ledger` directory.

*(Linux / WSL / macOS instructions: see [docs/INSTALL.md](docs/INSTALL.md).)*

### Step 2: Create the model Python environment & download base models

Both LoRA weights (`models/recall-lora/adapter.safetensors` and `models/keep-lora/`) are already bundled in this repository (9 MB each). You only need PyTorch + the two open base models (`peft` is **not** required):

```powershell
# 1. Create a dedicated model venv (use the CUDA wheel index if you have an NVIDIA GPU)
python -m venv .model-venv
.\.model-venv\Scripts\python -m pip install --upgrade pip
# NVIDIA GPU (CUDA 12.x):
.\.model-venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
# (Or CPU-only: .\.model-venv\Scripts\python -m pip install torch)
.\.model-venv\Scripts\python -m pip install transformers safetensors sentence-transformers huggingface_hub

# 2. Download BGE-M3 and the pinned Qwen3-Reranker-0.6B base
# (Mainland China mirror if needed: $env:HF_ENDPOINT = "https://hf-mirror.com")
.\.model-venv\Scripts\hf download BAAI/bge-m3 --local-dir .\models\bge-m3
.\.model-venv\Scripts\hf download Qwen/Qwen3-Reranker-0.6B --revision e61197ed45024b0ed8a2d74b80b4d909f1255473 --local-dir .\models\qwen3-base
```

*(CPU-only users only need `BAAI/bge-m3` and can skip downloading `Qwen3-Reranker-0.6B`.)*

### Step 3: Initialize Ledger + full dual-LoRA stack + agent adapters (one command)

**With NVIDIA CUDA GPU (recommended full stack):**

```powershell
agents-memory-ledger setup `
  --semantic-python (Resolve-Path .\.model-venv\Scripts\python.exe).Path `
  --embedding-model (Resolve-Path .\models\bge-m3).Path `
  --reranker-model (Resolve-Path .\models\qwen3-base).Path `
  --reranker-adapter (Resolve-Path .\models\recall-lora\adapter.safetensors).Path `
  --reminder-adapter (Resolve-Path .\models\keep-lora).Path
```

**Without CUDA GPU (CPU-only semantic recall):**

```powershell
agents-memory-ledger setup `
  --semantic-python (Resolve-Path .\.model-venv\Scripts\python.exe).Path `
  --embedding-model (Resolve-Path .\models\bge-m3).Path
```

`setup` creates your local store, loads the sidecar, auto-calibrates recall latency budgets on your hardware, installs adapters for detected clients (add `--no-agents` to register clients manually later with `agents-memory-ledger agents install <client>`), and runs a write/recall self-test.

**Verify the full stack is active:**

```powershell
agents-memory-ledger status
agents-memory-ledger doctor
```

Confirm `"enabled": true`, `"state": "ready"`, `"judge_loaded": true`, and (on CUDA) `"reminder_loaded": true`. Follow any client-specific finish steps printed under `next`.

<details>
<summary><strong>Fallback: Lexical-only install (no models / no GPU — not recommended for daily use)</strong></summary>

Pure lexical mode requires neither PyTorch nor model downloads (~90 MiB RAM), but misses ~75% of paraphrased and cross-lingual queries (`4/16` vs `11/16` in the benchmark above). Use it only for quick smoke testing or constrained environments:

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
- **Editable fact files + long document pointers:** facts ≤500 chars stay crisp in recall; longer references live in attached `.md` files so they never bloat prompts.

---

## Further reading & development

- [Recall LoRA (`models/recall-lora`)](models/recall-lora/) · [Reminder LoRA (`models/keep-lora`)](models/keep-lora/) · [Full Benchmarks (中文)](benchmarks/README.md) · [Training Results (中文)](docs/TRAINING-RESULTS.md)
- [Installation (中文)](docs/INSTALL.md) · [User Guide (中文)](docs/USER-GUIDE.md) · [Agent Adapters (中文)](docs/AGENT-ADAPTERS.md) · [Troubleshooting (中文)](docs/TROUBLESHOOTING.md) · [Backend Audit (中文)](docs/BACKEND-AUDIT-2026-12-11.md) · [Architecture (中文)](docs/ARCHITECTURE.md) · [Roadmap (中文)](docs/ROADMAP.md)

There is no PyPI release yet. To install into an existing virtual environment: `python -m pip install ".[mcp]"`. For development and tests (isolated temporary stores, no personal memory or credentials):

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

[MIT License](LICENSE) · [Third-party notices](NOTICE)
