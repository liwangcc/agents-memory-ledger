# Agents’ Memory Ledger

**English** | [简体中文](README.zh-CN.md)

**Measured, low-noise local long-term memory shared across AI coding agents.**

Instead of dumping an entire `MEMORY.md` or Obsidian Markdown folder into every prompt, Ledger keeps curated, versioned facts in one local SQLite store. Before each turn, a lightweight local sidecar (**BGE-M3** + one shared **Qwen3-Reranker-0.6B** base running two bundled 9 MB LoRAs for recall judging and save reminders) injects only relevant facts — and stays silent on small talk.

[Recommended Full Install (`-Full`)](#install-recommended-full-semantic--dual-lora) · [Public Benchmarks & 120K Code Stress Test](#benchmarks--resource-footprint) · [Client Support (7 Agents)](#client-support) · [Try It in a Fresh Chat](#try-it-in-a-fresh-chat) · [Download ZIP](https://github.com/liwangcc/agents-memory-ledger/archive/refs/heads/main.zip)

![Agents' Memory Ledger public benchmarks (LoCoMo 10-conv, LongMemEval-S) and 120K real-code anti-poisoning comparison](docs/images/public-benchmarks-comparison.en.svg)

---

## Why Ledger?

| Problem | How Ledger solves it |
|---|---|
| **One agent, many chats** | Tell Claude Code that regression tests need a separate database. In a fresh chat about testing, Ledger recalls that rule before the first answer — even when phrased differently or in another language. When rules change, edit the fact in place with version history instead of piling up conflicting notes. |
| **Multiple agents on one machine** | Codex, Claude Code, Hermes, Antigravity, OpenCode, DeepSeek Harness, and ZCode share one local loopback service and database. Change a deadline in Hermes and Codex receives an in-turn correction on its next tool return; stale writes are rejected by optimistic locking (`rev`). |
| **Markdown / naive RAG noise** | Every component is benchmarked on public synthetic and holdout suites: cross-lingual semantic retrieval + LoRA reranking + LoRA save-reminder gating keep recall accurate while cutting non-target clutter. |
| **Local-first & modest footprint** | Runs completely locally. Full dual-LoRA stack uses **~264 MiB system RAM** (service + sidecar) and **~2.4–2.5 GiB dedicated VRAM** — comfortable on an RTX 3060, laptop GPU, or 4 GB GPU. CPU-only semantic mode is also supported. |

---

## Benchmarks & Resource Footprint

### 1. Public Memory Benchmarks (Full 10-Conv LoCoMo + LongMemEval-S) & 120K Real-Code Anti-Poisoning

Measured completely locally on the same RTX 4060 Laptop (8 GB VRAM) with the same **DeepSeek** reader across two independent full evaluations:

#### A. Full Public Conversational Memory: LoCoMo (10 Convs, 1,986 Qs) + LongMemEval-S (102 Qs)

Identical dated text chunks, identical DeepSeek reader (`temperature=0`), up to 5 facts per query across 5 local memory stacks (full methodology, per-query CSV, and 12,666 deduplicated receipts in [`results/full-local/README.md`](results/full-local/README.md) · [`metrics.md`](results/full-local/metrics.md)):

| Local stack (Full LoCoMo 10 convs, 1,986 Qs) | Hit (/1,527) | All-found (/1,527) | **Evidence Precision** | Upstream F1 | Word F1 | Adv. Abstain (/446) | Avg Body Tokens | LongMemEval-S Update (/72) · Abstain Silence (/30) · Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Ledger Full Dual-LoRA** | 1,168 | 960 | **28.54% (#1, 9/9 on unseen convs)** | **38.97** *(94.5% of best)* | 41.15 | 422 | **186.0 (-43%)** | 53/72 · **12/30 silent (0 tok)** · **228.6 tok** |
| Hindsight-local (`hs-rerank-1`) | **1,265** | **1,050** | 19.29% | **41.24** | **44.81** | 420 | 326.5 | **58/72** · 0/30 *(30/30 full-5)* · 399.3 tok |
| Mem0-plus (`fastembed+BM25+spaCy`) | 1,158 | 948 | 17.17% | 37.09 | 41.17 | **426** | 300.9 | **58/72** · 0/30 *(30/30 full-5)* · 404.9 tok |
| Mem0 / BGE-M3 Top-5 | 1,112 | 902 | 16.23% | 35.44 | 39.16 | 420 | 252.7 | 56/72 · 0/30 *(30/30 full-5)* · 401.0 tok |
| Claude-Mem local | 926 | 768 | 12.97% | 31.75 | 34.99 | 425 | 279.3 | 56/72 · 0/30 *(30/30 full-5)* · 374.8 tok |

- **94.5% of the top upstream F1 at 57% of the context tokens:** across all 9 unseen LoCoMo conversations, Ledger wins evidence precision **9 / 9** (`28.54%` vs `12.97%–19.29%`) and outperforms `Mem0-plus` (+1.88), `Mem0` (+3.53), and `Claude-Mem` (+7.22) on upstream F1; main remaining gaps are temporal localization, multi-hop completeness, and unpaired state overwrites (detailed honestly in [`results/full-local/README.md`](results/full-local/README.md)).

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

### 2. External 3-way comparison on 100 queries: Ledger vs. Holographic vs. Obsidian (Hermes CLI)

![Agents' Memory Ledger vs. Holographic v0.30.1 vs. Obsidian MOC benchmark comparison](docs/images/benchmark-comparison.svg)

Measured on the **exact same** 100% synthetic 30-fact, 100-query bilingual & distractor suite ([`benchmarks/synthetic-semantic.json`](benchmarks/synthetic-semantic.json): 30 fictional engineering rules, 60 positive queries mixing named + zero-lexical-overlap cross-lingual paraphrases, 40 negative queries including general CS distractors sharing keywords with stored facts; Windows + RTX 4060 Laptop GPU):

- **Upstream Holographic `v0.30.1`** ([`benchmarks/run_holographic.py`](benchmarks/run_holographic.py)): unmodified upstream provider (commit `76689f95`), tested both **with its native `embeddings: on` + z-score outlier gate (`z_bar(N, margin=1.0)`) using the exact same local `bge-m3`** and lexical-only.
- **Obsidian Vault + Standing MOC** ([`benchmarks/run_obsidian.py`](benchmarks/run_obsidian.py)): modeled after mainstream X (Karpathy LLM Wiki), YouTube (MOC + `CLAUDE.md`), and Douyin/Bilibili tutorials — two Markdown folders (`notes/engineering/`, `notes/operations/`, 30 notes with YAML frontmatter & `[[wikilinks]]`) + standing `index.md` MOC (~826 tokens/turn), driven by **Hermes CLI** (`deepseek-v4.1-flash-1017`, `--reasoning none`, isolated `--ignore-rules -t file`).

| System (same 30 facts, 100 queries) | Recall (Hit@5, /60) | Item Precision / SNR | Token Signal Density *(target / memory tokens)* | False alarms (/40 neg) | Retrieval latency (P50 / P95) | Memory token overhead / query | Extra tool calls | Local RAM / VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ledger Full Stack (`bge-m3` + `Qwen3-Reranker-0.6B` + `recall-lora` + `keep-lora`)** | **60 / 60 (100.0%)** | **88.2% (7.50 : 1)** | **50.0%** *(1,444 / 2,888)* | **8 / 40** *(32/40 inject 0 tok)* | **140.8 / 165.8 ms** | **~29 tokens** | **0** | 264 MiB / 2.37 GiB |
| Ledger (`bge-m3` embedding only) | 57 / 60 (95.0%) | 72.2% (2.59 : 1) | 41.4% | 18 / 40 | 52.4 / 71.8 ms | ~33 tokens | **0** | 205 MiB / 1.21 GiB |
| Ledger (lexical-only fallback) | 42 / 60 (70.0%) | 68.9% (2.21 : 1) | 39.6% | 15 / 40 | 24.6 / 29.9 ms | ~26 tokens | **0** | 98 MiB / 0 |
| Upstream Holographic `v0.30.1` + **`bge-m3` outlier gate** *(same kw)* | 49 / 60 (81.7%) | 70.0% (2.33 : 1) | 40.1% | 17 / 40 | 29.6 / 50.0 ms *(in-process + local HTTP)* | ~29 tokens | **0** | ~1.2 GiB VRAM |
| Upstream Holographic `v0.30.1` + **`bge-m3` outlier gate** *(no kw)* | 49 / 60 (81.7%) | 72.1% (2.58 : 1) | 41.3% | 15 / 40 | 30.3 / 54.0 ms *(in-process + local HTTP)* | ~29 tokens | **0** | ~1.2 GiB VRAM |
| Upstream Holographic `v0.30.1` *(lexical only, same kw)* | 42 / 60 (70.0%) | 68.9% (2.21 : 1) | 39.6% | 15 / 40 | 3.7 / 5.8 ms *(in-process)* | ~26 tokens | **0** | in-process |
| Obsidian Vault + Standing MOC *(Hermes CLI, `deepseek-v4.1-flash-1017`)* | 59 / 60 (98.3%) | 98.3% *(file reads only; **+2,940 irrelevant MOC lines**)* | **0.34%** *(1.7% vs MOC alone)* | 1 / 40 file reads *(**40/40** receive 826-tok MOC)* | **6,726 / 8,207 ms** *(when reading; 5,759 ms all-query P50)* | **+4,192 net input tokens** *(826 MOC + tool round-trip)* | **63** | 0 *(cloud LLM)* |

**What the external numbers actually show:**
- **vs. Upstream Holographic `v0.30.1` (even with `bge-m3` + z-score outlier gate):** Enabling Holographic's native outlier gate lifts its recall from `42/60` (70.0%) to **`49/60` (81.7%)**, but it still misses 11/60 cross-lingual paraphrases and passes through lexical distractor false alarms (`21` non-target facts, `17/40` false alarms, SNR `2.33 : 1`). Using the **exact same `bge-m3` model**, Ledger Full Stack pushes recall to **60 / 60 (100.0%, +18.3 pts)**, raises SNR by **3.2× (`2.33 : 1 → 7.50 : 1`)**, and cuts non-target noise by **62% (`21 → 8`)** with **0** extra wrong facts on all 60 positive queries — for ~141 ms local latency and 2.37 GiB VRAM (peaks around **2.51 GiB** on larger batches; see [`results/round-v4.md`](results/round-v4.md)).
- **vs. Obsidian Vault + Standing MOC:** With only 30 notes, a strong cloud LLM reading the full MOC achieves high file-read accuracy (`59/60`) — **but the standing index itself is permanent prompt noise, plus tutorials rarely measure the real cost**:
  - **The standing MOC is constant noise (`0.34%` token signal density):** every single turn — including all 40 negative/chit-chat turns — gets injected with all 30 catalog entries (**826 tokens × 100 = 82,600 standing MOC tokens**, **2,940 irrelevant catalog lines**). Even ignoring tool round-trips, useful target text is only **1.7%** of the injected MOC tokens; counting full net extra input tokens (`419,228`), token signal density drops to **0.34%** vs. **50.0%** for Ledger (**~147× cleaner**).
  - **48× slower retrieval:** **6.73 s P50 / 8.21 s P95** waiting on tool-call round-trips before answering (vs. **0.14 s** for Ledger).
  - **~145× more prompt tokens burned on memory:** **+4,192 net extra input tokens/query** (**419,228** extra input tokens over 100 queries; `881,896` total tokens vs. `2,888` injected tokens for Ledger). Even when API prefix caching absorbs repeated static prefixes (834,944 cached reads in this 1-turn test), every tool-call round-trip still re-sends the growing conversation history in real multi-turn chats.
  - **Linear context bloat at scale:** at 300–1,000 notes, the standing MOC alone balloons to ~8,000–27,000 tokens/turn, with no version locking (`rev`) or cross-agent in-turn corrections.
  - **Best-case bias of isolated Q&A (pull vs. push):** Obsidian relies on the LLM *actively deciding* to check notes (**pull-based**). This clean single-question benchmark (`-t file` only, zero code/log clutter) is an **upper bound** for Obsidian — in real long coding tasks, models get absorbed in debugging/editing and silently skip checking the vault, whereas Ledger's pre-turn hook (**push-based**) runs deterministically regardless of task complexity.
- Verifiable JSON receipts: [Ledger full](benchmarks/results/windows-semantic-bench-full.json) · [Ledger BGE-M3](benchmarks/results/windows-semantic-bench-embedding.json) · [Ledger lexical](benchmarks/results/windows-semantic-bench-lexical.json) · [Holographic + BGE-M3 outlier gate (kw)](benchmarks/results/windows-semantic-bench-holographic-emb-kw.json) · [Holographic + BGE-M3 outlier gate (no-kw)](benchmarks/results/windows-semantic-bench-holographic-emb-nokw.json) · [Holographic lexical](benchmarks/results/windows-semantic-bench-holographic-kw.json) · [Obsidian + Hermes CLI](benchmarks/results/windows-semantic-bench-obsidian-hermes.json).

### 3. End-to-end real task execution (10 unguessable tasks buried in 60 memories)

To test real coding/ops work rather than trivia Q&A, we buried 10 unique project constraints (exact DB port `55432`, dark canvas hex `#1E1D1B`, backup bucket `archive-ro`, staging SMTP `Mailpit:1025`, incident channel `#inc-bridge`, DLQ `dlq-urgent`, `UPDATE_GOLDEN=1`, Friday `16:00` freeze, `Okabe-Ito` palette, `20`-min hardware-key timeout) inside a **60-fact** store and ran all 10 tasks end-to-end on the **same Hermes CLI agent** (`deepseek-v4.1-flash-1017`, `--reasoning none`, [`benchmarks/real-tasks.json`](benchmarks/real-tasks.json)):

| Arm (60 buried facts, 10 real tasks) | Tasks passed | Memory lookup P50 | End-to-end turn P50 | Total time (10 tasks) | Total tokens (10 tasks) | Avg tokens / task |
|---|---:|---:|---:|---:|---:|---:|
| No-Memory baseline | 1 / 10 (10%) | — | 5.51 s | 108.9 s | 44,673 | 4,467 |
| **Ledger Full Dual-LoRA (Push)** | **10 / 10 (100%)** | **0.20 s** *(199 ms)* | **5.56 s** | **70.2 s** | **48,557** *(+8.7% vs no-memory)* | **4,856** |
| Obsidian 60-note Vault + MOC (Pull) | 10 / 10 (100%) | **6.28 s** *(31.5× slower)* | **8.62 s** *(+55%)* | 89.5 s | **124,760** *(2.57× more)* | **12,476** |

- Without memory, the model fails **9 / 10** tasks (only guessing `Mailpit:1025` once).
- **Ledger (push)** delivers **10 / 10** in **5.56 s P50** — virtually identical to no-memory latency (`5.51 s`) — for only **+8.7%** extra tokens (`48.6k` total).
- **Obsidian 60-note MOC (pull)** burns **2.57× more total tokens** (`124.8k`, **+76.2k extra tokens** across just 10 tasks, with a 1,466-token standing MOC on every call) and takes **31.5× longer** on memory lookup (`6.28 s` vs `0.20 s`). Verifiable receipt: [`benchmarks/results/windows-real-tasks-comparison.json`](benchmarks/results/windows-real-tasks-comparison.json) · runner: [`benchmarks/run_real_tasks.py`](benchmarks/run_real_tasks.py).

### 4. Bundled `keep-lora` (save-reminder LoRA) on unseen holdout sets

[`models/keep-lora`](models/keep-lora/) shares the same `Qwen3-Reranker-0.6B` base (loaded once on CUDA, ~50 ms/message) to decide whether a user message states something worth saving:

| Benchmark (100 unseen messages: 50 to keep, 50 ordinary) | Method | Reminded on keep (/50) | False reminders (/50) |
|---|---|---:|---:|
| **K-A5** (general unseen holdout) | Built-in reference library + word list | 29 / 50 | 14 / 50 |
| **K-A5** (general unseen holdout) | **Bundled `keep-lora` (0.6B, local CUDA)** | **50 / 50** | **3 / 50** |
| **K-A6** (every message contains a trigger word like *"remember"*) | Word list alone | 50 / 50 | 50 / 50 |
| **K-A6** (every message contains a trigger word) | **Bundled `keep-lora` (0.6B, local CUDA)** | **49 / 50** | **2 / 50** |

Full training & acceptance logs: [`docs/TRAINING-RESULTS.md`](docs/TRAINING-RESULTS.md) (中文).

### 5. Larger held-out & historical recall benchmarks (`recall-lora`, 360 & 618 queries)

- **360-row held-out `J-H` (165 answerable + 195 negative):** raising the full-text threshold to the current `KEEP=0.20` kept **147 / 165 (89.1%) Hit@5** with **0** targets lost (the 4 dropped from full text remained as pointers) while cutting wrong full-text facts on answerable queries by **72% (`97 → 27`)** and noise rows by **62% (`81 → 31`)** ([`benchmarks/results/keep-threshold-J-H.json`](benchmarks/results/keep-threshold-J-H.json)).
- **Bounded CUDA 2-hop contextual recall (`TWO_HOP_STRICT=3.0`, zero retraining of `recall-lora`):** adds **0** extra non-target facts on both the 100-query bilingual suite (`60/60`, `8` non-target, SNR `7.50`) and the 258-row `J-dev` dense-store pool (199-fact stores: `16` wrong full-text, `11/123` noise rows, SNR `4.96` — suppressing all `167` raw lexical 2-hop distractors), while lifting synthetic 2-hop bridge→leaf full-chain recall from **8 / 18 (44.4%)** to **16 / 18 (88.9%)** with **0 / 18** same-bridge distractor hits and **0** extra negative false alarms.
- **618-row predecessor comparison (300 answerable):** Hit@5 counts queries with a target in the top 5 full-text results; non-target counts total extra facts shown across all 618 inputs:

| Predecessor configuration | Hit@5 | Facts shown | Non-target facts | Noise rows | Confusion rows |
|---|---:|---:|---:|---:|---:|
| Holographic v0.31.4, no keywords | 206 / 300 (68.7%) | 1,139 | 915 | 142 | 45 |
| Holographic v0.31.4, same keywords (baseline) | 244 / 300 (81.3%) | 1,273 | 1,004 | 155 | 52 |
| Predecessor with stock Qwen3-Reranker-0.6B | 273 / 300 (91.0%) | 822 | 524 | 129 | 31 |
| Fine-tuned `recall-lora` + refitted coefficients | **276 / 300 (92.0%)** | **673** | **365 (-63.6%)** | **122** | **31** |

The LoRA was trained on 27 synthetic stores (23,328 pairs) and held-out evaluated on 3 stores (2,592 pairs; AUC **0.9919 → 0.9976**). Changing only weights without refitting coefficients gave **272/300** and **263** non-target facts. These are historical retrieval benchmarks, not end-to-end chat answer accuracy. [Full measurements and reproduction notes](benchmarks/README.en.md) · [Original receipts](https://github.com/liwangcc/hermes-optimization/blob/9305d5112f2b461d1a4704db269a670638a56924/memory/recall-race/finetune/receipts/subset-618.txt).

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
| **NVIDIA GPU (≥4 GB VRAM, e.g. RTX 3060 / 4060 / laptop GPU)** | **Full stack**: `bge-m3` + `Qwen3-Reranker-0.6B` + `recall-lora` + `keep-lora` | ~140–300 ms | ~264 MiB RAM + ~2.4–2.5 GiB VRAM |
| **CPU-only or integrated GPU (no CUDA)** | **Semantic embedding**: `bge-m3` (skip reranker on CPU) | ~0.4–2.5 s (auto-calibrated by `setup`) | ~200 MiB–2 GiB RAM |
| **Apple Silicon (MPS)** | `bge-m3` (+ optional reranker with `SEMANTIC_DEVICE=mps`; macOS full verification pending) | ~0.2–0.3 s (predecessor M-series receipt) | Unified memory |
| **No-model fallback** | Lexical-only (skips paraphrases & cross-lingual recall) | ~15 ms | ~90 MiB RAM |

### One-command full install on Windows PowerShell (recommended)

Requires **Python 3.11+**. Clone or extract the ZIP, then run **`install.ps1 -Full`**. It installs the Ledger CLI, detects CUDA vs. CPU, creates a dedicated `model-venv`, installs PyTorch + runtime packages, downloads `BAAI/bge-m3` (+ pinned `Qwen3-Reranker-0.6B` on CUDA), copies the bundled dual LoRAs into `%LOCALAPPDATA%\AgentsMemoryLedger\models`, runs `setup`, and verifies `status`:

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

Both LoRA weights (`models/recall-lora/adapter.safetensors` and `models/keep-lora/`) are bundled in this repository (9 MB each; `peft` is **not** required):

```powershell
python -m venv .model-venv
.\.model-venv\Scripts\python -m pip install --upgrade pip
# NVIDIA GPU (CUDA 12.x):
.\.model-venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
# (Or CPU-only: .\.model-venv\Scripts\python -m pip install torch)
.\.model-venv\Scripts\python -m pip install transformers safetensors sentence-transformers huggingface_hub

# Mainland China mirror if needed: $env:HF_ENDPOINT = "https://hf-mirror.com"
.\.model-venv\Scripts\hf download BAAI/bge-m3 --local-dir .\models\bge-m3
.\.model-venv\Scripts\hf download Qwen/Qwen3-Reranker-0.6B --revision e61197ed45024b0ed8a2d74b80b4d909f1255473 --local-dir .\models\qwen3-base
```

**Step 3: Initialize Ledger + full dual-LoRA stack + agent adapters**

```powershell
# With NVIDIA CUDA GPU (recommended full stack):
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

Verify with `agents-memory-ledger status` and `agents-memory-ledger doctor` (`"enabled": true`, `"state": "ready"`, `"judge_loaded": true`, and on CUDA `"reminder_loaded": true`).

</details>

<details>
<summary><strong>Fallback: Lexical-only install (no models / no GPU — not recommended for daily use)</strong></summary>

Pure lexical mode requires neither PyTorch nor model downloads (~98 MiB RAM), but misses 30% of realistic cross-lingual/paraphrased queries and produces 2.4× more non-target noise (`42/60`, `19` non-target vs `60/60`, `8` non-target above). Use it only for quick smoke testing or constrained environments:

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
