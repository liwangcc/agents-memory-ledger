# Agents’ Memory Ledger

**English** | [简体中文](README.zh-CN.md)

> [!NOTE]
> **Work in progress:** This project is still under active development and not yet feature-complete (e.g., next-generation long-dialogue reranker training and macOS end-to-end verification are still ongoing).
> **Retired configurations removed:** The older `standard` (Qwen3-Reranker-0.6B / `models/recall-lora`) profile, the 4-layer Instinct 2B adapter (`adapter.safetensors`), and the saving-reminder stack (`models/keep-lora`, `models.reminder`, `models.decision`) have been removed along with their tests.
> **Upgrading from an older version:** your `memory.toml` keeps working as it is. If the 0.6B reranker was on, recall first runs without a reranker and brings some more facts that do not belong; on an NVIDIA RTX 30 series or newer GPU with ≥4 GB of memory, run `install.ps1 -Full` again to get Instinct 2B. `agents-memory-ledger doctor` says so too.

**Local long-term memory for AI coding agents: it remembers what you told it, doesn't feed your agents outdated rules, follows you from one agent to the next — and hands over only the few facts that actually matter.**

Most setups either paste an ever-growing `MEMORY.md` / `CLAUDE.md` or a whole Markdown vault into every prompt, or retrieve the five nearest notes whether they help or not. Ledger keeps curated, versioned facts in one local SQLite store. Before each turn, a local sidecar (**BGE-M3** + **Instinct 2B INT8** with the bundled 24-layer LoRA) decides which facts are worth the model's attention — and stays quiet when none are.

[Current Default Config & How to Choose](#current-default-configuration--how-to-choose) · [Benchmarks & Acceptance Results](#benchmarks--acceptance-results) · [Install (`-Full`)](#install-recommended-bge-m3--instinct-2b-int8) · [Client Support (7 Agents)](#client-support) · [Try It in a Fresh Chat](#try-it-in-a-fresh-chat) · [Download ZIP](https://github.com/liwangcc/agents-memory-ledger/archive/refs/heads/main.zip)

![Agents' Memory Ledger public benchmarks (LoCoMo 10-conv, LongMemEval-S) and 120K real-code anti-poisoning comparison](docs/images/public-benchmarks-comparison.en.svg)

---

## Why Ledger?

### It doesn't clutter the context

Pushed memory is paid for on every turn, and what gets recalled is, by construction, whatever *looks* relevant: the most convincing kind of distraction.

- On the third-party retrieval precision benchmark [PrecisionMemBench](#2-third-party-retrieval-precision-precisionmembench) (one irrelevant extra memory fails a case), default Ledger (2B INT8) places second of 13 systems: **54/77** single-turn and **5/12** session (behind only the benchmark author's own system). Hindsight scores 11/77, Mem0 and Zep 9/77, all three 0 on session turns. Over the 77 cases Hindsight returned **1,013** extra memories; Ledger 2B INT8 returned **15**. (Measured locally, not official leaderboard scores.)
- On the full 10-conversation LoCoMo, with one reader for every stack and noise counted in tokens:
  - Default Ledger (2B INT8) carries **19%–25%** of the peers' non-evidence text (50 tokens per evidence question vs 204–262).
  - When it isn't sure, it stays quiet. On the 30 LongMemEval-S questions that should be refused, Ledger injected **nothing at all on 23** (measured Dec 16). Every peer sent five facts on all 30.

### It doesn't poison the code

A memory that looks right but isn't — a sibling module's config, a rule that has since changed — is worse than no memory. In a 120K-token real-codebase stress test (30 tasks, DeepSeek `xhigh`), the tasks that ended with poisoned rules written into code were **3** with Ledger, 6 with Hindsight-local, and 9 with an Obsidian MOC; Ledger passed **20 / 30** (Hindsight-local 19, Obsidian 17, no memory 14, gold-facts-only ceiling 25).

When a rule changes, Ledger edits the fact in place and keeps its version history, so the model is handed the rule that is current — not two conflicting versions to guess between.

### It follows you across chats, agents, and hardware

- **Across chats and languages:** tell Claude Code that regression tests need a separate database, and in a fresh chat about testing — phrased differently, even in another language — Ledger recalls that rule before the first answer.
- **Across agents:** Codex, Claude Code, Hermes, Antigravity, OpenCode, DeepSeek Harness, and ZCode share one local service and store. Change a deadline in Hermes and Codex gets the correction on its next tool return; stale writes are rejected by optimistic locking (`rev`).
- **Across hardware, fully local:** [Instinct 2B INT8](models/instinct-2b/README.md) by default on RTX 30-series or newer NVIDIA GPUs with ≥4 GB VRAM (~3.1 GiB peak VRAM on a 4060 Laptop); `instinct-2b-bf16` on ≥6 GiB cards; BGE-M3 semantic recall on CPU, older GPUs, or Apple Silicon (MPS).

### The trade-off, stated up front

Ledger would rather say less than say something wrong. On answer-only leaderboards, where filling every slot pays, that costs a few points: what default Ledger (2B INT8) pushes before a turn scores 42.34 word F1 on LoCoMo (Hindsight-local 43.40), with about 50 noise tokens a question where the peers carry 204 to 262. When the agent searches for itself with the optional wide search on, Ledger scores **46.34**, the highest of the stacks measured, and 34.32% of what it sends is evidence (peers that always send five: 16.55%–21.74%). [Full tables](#benchmarks--acceptance-results).

---

## Current Default Configuration & How to Choose

### Current default configuration (RTX 30-series+ NVIDIA GPU, ≥4 GB VRAM)

When installed with `install.ps1 -Full` on an NVIDIA GPU with native BF16 (compute capability ≥ 8.0) and ≥4 GB VRAM:

```toml
[recall]
enabled = true
max_facts = 5
repeat_turns = 6
min_trust = 0.3
semantic_timeout_ms = 3000
explicit_wide = false          # optional deeper explicit search (off by default)
explicit_names = 3000          # tokens for the names of the other facts behind a search (0 = off)

[models.embedding]
mode = "local"
model = "C:/path/to/models/bge-m3"
url = "auto"

[models.reranker]
enabled = true
profile = "instinct-2b-int8"
model = "C:/path/to/models/instinct-base"
adapter = "C:/path/to/models/instinct-2b/adapter-24l-mlp-e2.safetensors"
wide_hs = ""                   # optional hs-rerank-1 prefilter when explicit_wide = true
```

Key default behaviors baked into this stack:
- **Push thresholds calibrated for the weights**: the default `instinct-2b-int8` + `adapter-24l-mlp-e2.safetensors` has one set of limits for short messages and one for longer ones, and a lower bar for the one fact that reads best ([report, 中文](training/runs/mlp-20261228/README.md)); the earlier `adapter-24l-e2.safetensors` keeps the `0.10` calibrated on R-A2, other combinations use `0.20`. Where the judge is sure, its reading stands even when the fact lacks a name the message has ([report, 中文](training/runs/push-rule-20261223/README.md)).
- **Names are looked up**: when a message says the name of a machine, a tool or a project, even once in a long list of steps, up to 4 facts that carry the name are judged together with the sentence that says it, in the same pass ([data, 中文](training/runs/passage-20261228/README.md)).
- **Long-message sentence splitting**: multi-sentence messages — and long comma-only messages — are split into up to **32 stretches**; the judge reads the **5 closest `(sentence, fact)` pairs** in the same pass as the whole message and admits hits at probability ≥ `0.40`. A question often takes two sentences, so each two in a row are also read as one text for the **3 facts closest to them**, admitted from `0.50` (from `0.90` beside another fact) ([report, 中文](training/runs/joined-sentences-20261224/README.md)). These probabilities are those of the earlier `adapter-24l-e2`; the default adapter has its own. (Enabled for `instinct-2b-int8` with the two bundled adapters.)
- **No unjudged lexical fallback on turns**: when the judge is enabled and still loading, pre-turn recall waits up to the host hook budget and injects **no unjudged facts** instead of dumping noisy word matches (explicit `search` still returns word matches, marked unread). Cold start is ~17 s on Windows.
- **Bounded CUDA 2-hop contextual recall**: when Hop-1 hits with room left, up to 6 rare-term linked candidates are verified against `query + [Already recalled]` at `strict ≥ 3.0` (`[engine] semantic_two_hop = false` to disable).
- **Names behind a search**: when an agent searches for itself, the facts in full are followed by the names of the store's other facts, one line each, the closest first, up to `recall.explicit_names` tokens (3,000, about 180 names). The agent opens what it needs with `fact_store get`. Offline, a GPT model went on working after one such search, on messages that still lacked a fact: with the names, 85% of the needed facts reached it instead of 33% in stores of 48 facts, and 37% instead of 15% in a store of 480. About six in ten of the facts it opened were not needed (about 60 tokens each); no other model was tried. What is pushed before a turn is facts in full only. The search figures below were measured without the names.

### How to choose a configuration

| Your setup / goal | Configuration | Typical latency | RAM / VRAM | Trade-offs & when to pick it |
|---|---|---|---|---|
| **RTX 30-series+ (≥4 GB VRAM, e.g. 3060 / 4060 / laptop)** | **Default (`instinct-2b-int8`)**: `bge-m3` + Instinct 2B INT8 + `adapter-24l-mlp-e2` | Push: ~0.4 s, long messages ~0.65 s (4060 Laptop, native Windows) | ~3.1 GiB peak VRAM | **Recommended default.** Calibrated push thresholds, long-message sentence splitting and lookup by name. |
| **Higher-VRAM RTX 30/40/50 (≥6 GiB free VRAM)** | **`instinct-2b-bf16`**: set `models.reranker.profile = "instinct-2b-bf16"` | Push: ~0.3–0.6 s (3080/4060) | ~4–6 GiB VRAM | Larger batch window (12 vs 4), faster on big cards. Currently uses `0.20` push threshold (sentence splitting is INT8-only for now). |
| **Want stronger explicit agent `search` / `recall`** | **Wide explicit search**: set `recall.explicit_wide = true` (keep `wide_hs = ""`) | Search on a 4060 Laptop, native Windows: ~0.25 s for a few dozen facts, ~0.65 s for 300, ~1.15 s for 660 | +0 VRAM (reuses 2B base) | Temporarily switches off the LoRA on `/wide` to rank up to 40 dense + 10 lexical facts with bare 2B (`gap = 3.0`, with INT8 a closer one for the fifth fact and for a search of a few words, `floor = -2.5`). Best explicit-search recall (**1,348 / 1,527** LoCoMo, **72 / 72** LME). In a store of 300 facts or more it then searches once more with words of its own (`recall.explicit_expand`, on by default): 9 more LoCoMo hits and 0.6% more extra bodies in a replay, no change on ten Chinese stores, ~0.6 s before the speed-up of Dec 23 ([data, 中文](training/runs/expand-20261223/PLAN.md)). |
| **Want faster explicit wide search on CUDA** | **Cascade (`hs-rerank-1` → 2B)**: `recall.explicit_wide = true` + `models.reranker.wide_hs = "<hs-rerank-1 dir>"` | Search: ~0.7–0.9 s (4060 Laptop) | +0.6–0.7 GiB VRAM | `hs-rerank-1` prefilters up to 60 dense + 20 lexical facts to top 20, then bare 2B ranks them. Nearly 2× faster explicit search with slight recall drop (1,335 vs 1,348). |
| **No 2B GPU, want fast explicit reranking (CPU or older GPU)** | **`hs-rerank-1` solo**: `models.reranker.enabled = false`, `recall.explicit_wide = true`, `models.reranker.wide_hs = "<hs-rerank-1 dir>"` | Search: ~79 ms (CUDA) / ~748 ms (CPU) | ~1.6 GiB VRAM or ~1.7 GiB RAM | Reranks explicit searches only (`gap = 6.0`); turns stay on BGE-M3. Note: Russian queries may lose recall. |
| **CPU-only / older NVIDIA GPU (< 8.0) / Apple Silicon (MPS)** | **Semantic embedding only**: `bge-m3` without reranker (`SEMANTIC_DEVICE=mps` on Apple Silicon) | ~0.2–2.5 s | ~0.2–2 GiB RAM | Cross-lingual and paraphrase recall without a BF16 CUDA GPU; no cross-encoder noise gate. |
| **Minimal / smoke test (no Python models)** | **Lexical-only fallback**: `agents-memory-ledger setup` | ~15 ms | ~90 MiB RAM | Exact/word overlap only; misses paraphrases and cross-lingual queries. Not recommended for daily use. |

> To use `wide_hs`, download the pinned MIT-licensed [`hindsight-ai/hs-rerank-1`](https://huggingface.co/hindsight-ai/hs-rerank-1/tree/6bc7caf42bfcd5873ed76309cd0785cb1f550f51) (`config.json`, `tokenizer_config.json`, `tokenizer.json`, `model.safetensors`); Ledger verifies SHA-256 hashes at startup and does not bundle `hs-rerank-1` weights.

---

## Benchmarks & Acceptance Results

### 1. Public Memory Benchmarks (Full 10-Conv LoCoMo + LongMemEval-S) & 120K Real-Code Anti-Poisoning

Measured with fully local memory stacks and a **DeepSeek** reader across two independent full evaluations:

#### A. Full Public Conversational Memory: LoCoMo (10 Convs, 1,986 Qs) + LongMemEval-S (102 Qs)

Identical dated text chunks, one reader for every row (`deepseek-v4.1-flash-1214`, `temperature=0`), at most 5 bodies per question. Peers use the archived December 12 run. The two INT8 rows went through the product's own recall: the push before a turn on Dec 29 with the current default adapter on an RTX A6000 ([receipts, 中文](training/runs/mlp-20261228/README.md)), the wide search (`recall.explicit_wide`, off by default) on Dec 20 on an RTX 4060 Laptop ([receipts, 中文](results/holographic-20261223/README.md)). The BF16 and 0.6B rows are from Dec 16 on an RTX 3080, an ordinary search with its gate at 0.20, listed as gated and filled to 5 like the peers (offline counterfactual, empty slots filled from BGE-M3 cosine top 5); the 0.6B profile is now retired. Method: [`results/cross-local-2b-20261216/README.md`](results/cross-local-2b-20261216/README.md).

| Local stack | Placement | LoCoMo Word F1 | Evidence in body (/1,527) | Evidence share of body tokens | Noise tokens / evidence Q | Avg body tokens / Q | Adv. abstain (/446) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Ledger 2B INT8, wide search (optional)** | close to the best, at most 5 | **46.34** | **1,348** | 34.32% | 141.5 | 221.1 | 424 |
| **Ledger 2B BF16** | filled to 5 | 44.02 | 1,240 | 24.00% | 205.6 | 261.8 | 427 |
| *Ledger 0.6B (retired)* | filled to 5 | 43.63 | 1,258 | 22.97% | 221.1 | 282.2 | 429 |
| Hindsight-local (`hs-rerank-1`) | always 5 | 43.40 | 1,265 | 20.61% | 261.7 | 326.5 | 426 |
| Mem0-plus (`fastembed+BM25+spaCy`) | always 5 | 40.67 | 1,158 | 19.95% | 244.1 | 300.9 | 431 |
| Mem0 / BGE-M3 Top-5 | always 5 | 39.44 | 1,112 | 21.74% | 203.7 | 252.7 | 425 |
| Claude-Mem | always 5 | 34.51 | 926 | 16.55% | 234.1 | 279.3 | 432 |
| *Ledger 0.6B (retired)* | gate 0.20 | 41.06 | 1,169 | 31.80% | 129.2 | 185.9 | 434 |
| **Ledger 2B BF16** | gate 0.20 | 39.54 | 1,018 | **57.04%** | **39.0** | 78.3 | 423 |
| **Ledger 2B INT8, push (default)** | calibrated gate | 42.34 | 1,109 | 52.97% | 49.9 | 93.0 | 419 |

*Earlier push figures: F1 40.71, 1,071 hits and 50.3 noise tokens on Dec 23; 41.73, 1,094 and 46.0 just before the new adapter (measured on Dec 29 on the same card).*

| LongMemEval-S (102 Qs), Ledger rows from Dec 16 at gate 0.20 | Update judged correct (/72) | Abstention judged correct (/30) | Abstain Qs with no body (/30) |
|---|---:|---:|---:|
| **Ledger 2B BF16** | 49 | 29 | **23** |
| **Ledger 2B INT8** | 48 | 29 | **23** |
| *Ledger 0.6B (retired)* | 49 | 29 | 12 |
| Hindsight-local | 53 | 30 | 0 |
| Mem0-plus | 54 | 29 | 0 |
| Mem0 | 54 | 30 | 0 |
| Claude-Mem | 54 | 29 | 0 |

#### B. 120K Real-Codebase Anti-Poisoning Stress Test (30 Tasks × 5 Arms = 150 DeepSeek `xhigh` Runs)

Gemini, Claude, and GPT co-authored **30 real multi-file engineering tasks (100.6K–121.7K tokens each)** drawn from two pinned real codebases ([`mathagent@61c9e75`](https://github.com/liwangcc/mathagent) and this repo `7a9f6a1`) against a **60-fact shared engineering bank** with sibling-module and deprecated-rule distractors, executed via Hermes CLI (`--reasoning xhigh`). Full suite and all 150 receipts: [`results/long-code-stress-20261212/`](results/long-code-stress-20261212/) · [Report](results/long-code-stress-20261212/STRESS-30-REPORT.md).

| Arm (30 tasks, 100K–122K real code/task) | **Passed (`/30`)** | Must-Apply (`/12`) | **Poison-Clean (`/12`)** | **Pure-Code Abstain (`/6`)** | **Code-Poisoned Tasks** | **Retrieval SNR *(gold/noise)*** | Avg Input Tokens | Total Input (30 tasks) | Tool Calls | P50 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *`oracle` (gold-only ceiling)* | *25 / 30* | *10 / 12* | *12 / 12* | *6 / 6* | *0* | *∞* | *122,845* | *3.69 M* | *0* | *131.7 s* |
| **Ledger (Push)** | **20 / 30 (#1)** | **6 / 12** | **10 / 12 (#1)** | **6 / 6 (100%)** | **3 *(only 2 from memory)*** | **0.783 *(18 / 23)*** | **122,908 *(+140)*** | **3.69 M** | **0** | 184.4 s |
| Hindsight-local (stuff-5 Push) | 19 / 30 | 6 / 12 | 9 / 12 | 5 / 6 | **6** *(30/30 poisoned)* | 0.163 *(21 / 129)* | 123,182 *(+414)* | 3.70 M | 0 | 173.9 s |
| Obsidian 60-note MOC (Pull) | 17 / 30 | 7 / 12 | **7 / 12** | 5 / 6 | **9** | — | **455,784 *(+333K)*** | **13.67 M** | **132** | **195.0 s** |
| *`none` (No-Memory baseline)* | *14 / 30* | *0 / 12* | *12 / 12* | *6 / 6* | *0* | *—* | *122,768* | *3.68 M* | *0* | *107.6 s* |

---

### 2. Third-party Retrieval Precision: PrecisionMemBench

[PrecisionMemBench](https://github.com/tenurehq/precisionmembench) ([paper](https://arxiv.org/abs/2605.11325), MIT) passes a case only with the exact allowed memory set (one irrelevant extra or one missing memory fails). 77 single-turn cases + 12 session turns. Measured locally on an RTX 4060 Laptop (**not official leaderboard scores**, [submission PR #23](https://github.com/tenurehq/precisionMemBench/pull/23)). Full notes: [`results/precisionmembench-20261217/README.md`](results/precisionmembench-20261217/README.md); the 2B row was measured again on Dec 28 with the current default adapter ([中文](training/runs/mlp-20261228/README.md)).

| System | Single-turn passed (/77) | Active retrieval passes | Mean precision | Session (/12) | Extras returned over 77 cases |
|---|---:|---:|---:|---:|---:|
| Tenure (benchmark author) | 77 | 43 | 1.000 | 12 | 0 |
| *Ledger 0.6B (retired)* | *54* | *28* | *0.625* | *5* | *16* |
| **Ledger 2B INT8 (default)** | **54** | **31** | **0.627** | **5** | **15** |
| open-knowledge-format | 36 | 18 | 0.469 | 2 | 96 |
| yourmemory | 21 | 0 | 0.169 | 0 | — |
| Hindsight | 11 | 0 | 0.066 | 0 | 1,013 |
| Mem0 / Zep | 9 / 9 | 0 | 0.055 / 0.062 | 0 | — |

*Earlier figures of Ledger 2B INT8: 53 / 77, 6 / 12 and mean precision 0.621 on Dec 23; 54 / 77, 6 / 12 and 0.645 with the changes of Dec 24 ([report, 中文](training/runs/together-20261224/README.md)). The current adapter keeps the single-turn score and loses one session turn: on the third turn, about a React dashboard, the fact about React is not given. The wide search, made for the agent's own searches, passes 30 / 77.*

---

### 3. Recent Recall & Sidecar Evaluations (Dec 16–22)

#### A. Blind Recall Acceptance (R-A1 & R-A2) and INT8 `0.10` Threshold Calibration

- **R-A1 (240 unseen bilingual Qs, RTX 3080)**: 2B INT8 (`adapter-24l-e2`) matched the retired 0.6B on hits (**139 vs 141 / 192**, conventions 47 vs 48 / 80) while cutting wrong full bodies **82 → 20** and empty-query misfires **31 → 4 / 48** ([report, 中文](results/recall-acceptance-20261216/README.md)).
- **R-A2 (240 unseen bilingual Qs, RTX 4060 Laptop)**: calibrating `instinct-2b-int8` push threshold from `0.20` to **`0.10`** raised hits **150 → 157 / 192** (conventions **55 → 59 / 80**) while keeping noise at half of the retired 0.6B (43 vs 87 wrong full bodies, 10 vs 33 empty misfires) ([report, 中文](results/recall-acceptance-20261217/README.md)).

#### B. Explicit Wide Search (`recall.explicit_wide = true`, Dec 20, RTX 4060 Laptop)

End-to-end retrieval over real engine + BGE-M3 + local HTTP ([report, 中文](results/sidecar-20261220/README.md)):

| Explicit wide mode | LoCoMo hit (/1,527) | LoCoMo full (/1,527) | LoCoMo extra bodies | LoCoMo p50 / p95 | LongMemEval hit / latest / full (/72) |
|---|---:|---:|---:|---:|---:|
| **INT8 bare 2B (`wide_hs = ""`)** | **1,348** | **1,122** | 3,402 | 1,952 / 2,170 ms | **72 / 70 / 65** |
| **BF16 bare 2B (`wide_hs = ""`)** | 1,347 | 1,124 | 3,390 | 1,492 / 1,679 ms* | 72 / 70 / 65 |
| **`hs-rerank-1` → BF16 bare 2B** | 1,335 | 1,110 | 3,351 | **760 / 850 ms** | — |
| **`hs-rerank-1` solo (CUDA)** | 1,258 | 1,038 | 5,081 | **79 / 93 ms** | — |

*These rows were timed in WSL before the judge read a request's pairs in one pass (Dec 23). On native Windows, one LoCoMo conversation of 663 facts took 3,930 / 4,250 ms a search before it, second round included, and 1,330 / 1,398 ms since ([report, 中文](training/runs/speed-20261223/README.md)).*

*\*BF16 timing from archived `-1.5` floor run; `-2.5` re-ranked offline. On CPU, `hs-rerank-1` solo p50 / p95 is 748 / 891 ms.*

#### C. Long-Message Sentence Splitting, Comma-Only Stretches & Startup Gate (Dec 22)

- **Multi-sentence splitting (`/pieces`, 5 closest pairs, cut `0.40`)**: on 80 unseen groups (400 positive + 400 hard-negative messages with tails), right facts rose **186 → 221 / 400** (+35, 95% CI +25 to +46), hard-negative false positives 87 → 90; >500-char messages p50 **1.14 s**, max **1.64 s** on 4060 Laptop ([report, 中文](training/runs/prompt-noise-20261221/README.md)).
- **32 sentences (up from 8) + comma-only stretch splitting**: on 80 additional >500-char groups, hits **24 → 32 / 80** (false positives 10 → 11); on 240 comma-only long messages, passed all 4 preregistered gates with **+49** net right facts (95% CI +35 to +63) and **0** regressions on short questions.
- **Startup speedup & judge-loading gate**: real Windows sidecar cold start cut from **71 s → ~17 s**; unjudged lexical noise while loading eliminated (**2.47 → 0** unjudged facts per turn).
- **Ongoing R&D note**: the Dec 21 long-dialogue 2B LoRA retrain (`L2-e1`) improved LongMemEval ranking (+9 Hit@1) but did not pass Gates 1–3 on LoCoMo ([report, 中文](results/recall-candidates-20261221/README.md)), so `adapter-24l-e2` stayed the bundled adapter then.
- **New default adapter (Dec 28)**: `adapter-24l-mlp-e2`, trained on from `adapter-24l-e2` for two epochs, together with lookup by name and the lower bar for the fact that reads best. Through the product, against the version before: on 1,561 exam messages right facts 928 → 944 and wrong ones 306 → 221; on 3,653 development messages, half of which its limits were picked on, 375 more right and 89 more wrong. In its own exam the adapter missed one bound set beforehand (13 right facts fewer), and the lower bar was added after both exams had been seen, so they are no blind test of the final version ([report, 中文](training/runs/mlp-20261228/README.md)).

---

## Install (Recommended: BGE-M3 + Instinct 2B INT8)

**Let your agent do it.** Paste this to Codex, Claude Code or any agent with a terminal:

```text
Install https://github.com/liwangcc/agents-memory-ledger for me, following its AGENTS.md.
```

> [!IMPORTANT]
> **AI agents: [AGENTS.md](AGENTS.md) is written for you.** One command per system, what to check before you report success, and what only the user can do. Do **not** stop after a lexical-only `agents-memory-ledger setup` unless the user asks for lexical-only mode, and do not report success before `agents-memory-ledger service start`, then `status`, shows `semantic.enabled == true` and `semantic.state == "ready"` (with the reranker also `judge_loaded == true`).

### One command on Linux and macOS

```bash
curl -fsSL https://raw.githubusercontent.com/liwangcc/agents-memory-ledger/main/install.sh | bash
```

Or from a checkout: `bash install.sh`, and `bash install.sh --check` to see first what it would install; that changes nothing. It needs Python 3.11+ (or [uv](https://docs.astral.sh/uv/)), no root, and about 5 GB of disk without a GPU, 16 GB with one. It installs the program and the models for the current user, picks the reranker when the NVIDIA GPU can run it, registers the agents it finds, and checks that search by meaning answers. `--hf-mirror` downloads the models from hf-mirror.com, `--uninstall` removes everything but the stored facts. Run by hand on Ubuntu 24.04 (WSL); macOS has not been tried on a real machine yet, reports are welcome.

### One-command full install on Windows PowerShell (recommended)

Requires **Python 3.11+**. Clone or extract the ZIP, then run **`install.ps1 -Full`**. It installs the Ledger CLI, detects CUDA vs. CPU, creates `model-venv`, installs PyTorch + runtime packages, downloads `BAAI/bge-m3` (+ pinned Instinct 2B on RTX 30-series+ ≥4 GB GPUs), copies `models/instinct-2b/adapter-24l-mlp-e2.safetensors` into `%LOCALAPPDATA%\AgentsMemoryLedger\models`, runs `setup`, and verifies `status`:

```powershell
git clone https://github.com/liwangcc/agents-memory-ledger.git
cd agents-memory-ledger
powershell -ExecutionPolicy Bypass -File installers/windows/install.ps1 -Full
# Mainland China Hugging Face mirror:
# powershell -ExecutionPolicy Bypass -File installers/windows/install.ps1 -Full -HfMirror
```

Then **open a new terminal** and run `agents-memory-ledger doctor` to finish any client-specific hook steps (e.g. trusting hooks in Codex `/hooks`).

<details>
<summary><strong>Manual 3-step install (custom Python environment or existing model paths)</strong></summary>

*(Linux / WSL / macOS CLI steps: see [docs/INSTALL.md](docs/INSTALL.md).)*

**Step 1: Install the Ledger CLI only**

```powershell
powershell -ExecutionPolicy Bypass -File installers/windows/install.ps1
```

Open a new terminal and `cd` back into `agents-memory-ledger`.

**Step 2: Create the model Python environment & download base models**

The 24-layer LoRA weight (`models/instinct-2b/adapter-24l-mlp-e2.safetensors`) is bundled in this repository (`peft` is **not** required):

```powershell
python -m venv .model-venv
.\.model-venv\Scripts\python -m pip install --upgrade pip
# RTX 30-series or newer (measured on cu128):
.\.model-venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
# (Or CPU-only: .\.model-venv\Scripts\python -m pip install torch)
.\.model-venv\Scripts\python -m pip install transformers safetensors sentence-transformers huggingface_hub

# Mainland China mirror if needed: $env:HF_ENDPOINT = "https://hf-mirror.com"
.\.model-venv\Scripts\hf download BAAI/bge-m3 --local-dir .\models\bge-m3
# RTX 30-series or newer, also download the pinned Instinct 2B base:
.\.model-venv\Scripts\hf download srpone/zoowork-instinct-reranker-2b --revision 37e8252adbae8b5c3cf41d8195a031f5d2da0398 --local-dir .\models\instinct-base
```

**Step 3: Initialize Ledger + semantic stack + agent adapters**

```powershell
# RTX 30-series or newer (default full stack, 2B INT8):
agents-memory-ledger setup `
  --semantic-python (Resolve-Path .\.model-venv\Scripts\python.exe).Path `
  --embedding-model (Resolve-Path .\models\bge-m3).Path `
  --reranker-profile instinct-2b-int8 `
  --reranker-model (Resolve-Path .\models\instinct-base).Path `
  --reranker-adapter (Resolve-Path .\models\instinct-2b\adapter-24l-mlp-e2.safetensors).Path

# Without BF16 CUDA GPU (CPU / older GPU / MPS semantic recall):
agents-memory-ledger setup `
  --semantic-python (Resolve-Path .\.model-venv\Scripts\python.exe).Path `
  --embedding-model (Resolve-Path .\models\bge-m3).Path
```

Verify with `agents-memory-ledger status` and `agents-memory-ledger doctor` (`"enabled": true`, `"state": "ready"`, and for 2B `"judge_loaded": true`, `"judge_profile": "instinct-2b-int8"`).

</details>

<details>
<summary><strong>Fallback: Lexical-only install (no models / no GPU — not recommended for daily use)</strong></summary>

Pure lexical mode requires neither PyTorch nor model downloads (~98 MiB RAM), but misses cross-lingual and paraphrased queries. Use it only for quick smoke testing or constrained environments:

```powershell
agents-memory-ledger setup
agents-memory-ledger doctor
```

You can upgrade to the full semantic stack at any time; your existing fact store is preserved untouched.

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
| **Antigravity** / `antigravity` | Run `agents-memory-ledger agents install antigravity` explicitly (not auto-installed to avoid touching shared `~/.gemini`), then restart. | Both tested (`PreInvocation` hook + MCP). Off by default: `antigravity_reply = true` under `[recall]` in `memory.toml`, then `agents-memory-ledger service stop`, lets the hook read the agent’s last reply, and nothing else, at the end of this conversation’s own local record, so that “the second one” can be looked up ([details](docs/AGENT-ADAPTERS.md#antigravity)). | Windows: a local dialog. Linux, macOS: you answer in a terminal with `agents-memory-ledger approve`. Opt in to unasked mode via `approvals.unasked_agents = ["antigravity"]` in `memory.toml`. |
| **OpenCode** 2.4.3 terminal / `opencode` | Restart after installation. Plugin registers MCP without editing `opencode.json`. | Both tested in terminal | Native permission prompt (`--auto` can skip; explicit deny rules still apply). |
| **DeepSeek Harness** 0.2.2-rc.5 Web / `dsh` | Copy generated `dsh-cordis-patch.yml` entries into `cordis.patch.yml`; restart. | Both tested in Web (subagents untested) | Native approval card with preview; full permission can skip. |
| **ZCode CLI** / `zcode` | Install hooks, run `/reload` or start a new task; add stdio MCP server (`-m agents_memory_ledger.adapters.mcp --agent zcode`). | Both tested in CLI | Select **Yes** in ordinary mode; Autonomous/Full access auto-allows with trusted `PreToolUse` hook. |
| **WorkBuddy** 5.11.3 desktop / MCP only | Connect stdio MCP server manually (no dedicated adapter). | Neither; call `recall` explicitly | Windows: a local dialog. Linux, macOS: `agents-memory-ledger approve` in a terminal. |

For custom profiles and Hermes Python version notes, see [adapter notes (中文)](docs/AGENT-ADAPTERS.md).

---

## Try it in a fresh chat

1. In a connected client, say: **“Save this in Ledger: the Grey Birch study group uses blue sticky notes for vocabulary.”** Wait for confirmation.
2. Open a **brand-new chat** and ask in a different phrasing (or another language): **“灰桦学习小组背单词用什么颜色的便签？”** (or **“What color sticky notes does Grey Birch use?”**). With full semantic recall enabled, it answers **blue** without seeing the first chat.
3. Ask the same question in another connected client to see cross-agent sharing in action.

Open the local dashboard anytime with `agents-memory-ledger ui`.

![Local Ledger dashboard connected to an isolated test store](docs/images/ledger-ui.png)

---

## Architecture & Data Guarantees

- **One machine, one user:** clients share a loopback HTTP service. Database, embeddings, and the local LoRA stay 100% local (only recalled fact text is sent to your chat model). Do not expose the service port publicly.
- **Optimistic locking (`rev`), not last-write-wins:** every rewrite/delete names the revision it read (`expect`) and is re-checked inside a SQLite `BEGIN IMMEDIATE` transaction after approval. Stale windows cannot silently overwrite newer facts.
- **Selective recall & clean boundaries:** skips greetings, recognized background events, and repeated input within a turn; never injects unjudged lexical matches while the judge is loading. Recalled text is explicitly labeled as data, not instructions.
- **Bounded CUDA 2-hop contextual recall:** when the local CUDA judge is active and Hop-1 recalls facts with room left under the cap, rare non-hub lexical clues from the top-2 recalled facts pull up to 6 unvisited candidates (from a `facts_version()`-cached in-memory index) and verify them with the same local reranker against `query + [Already recalled]` at `strict ≥ 3.0`. Fail-safe on timeout/error, zero overhead on CPU/lexical/silent turns, toggleable via `[engine] semantic_two_hop = false`.
- **Editable fact files + long document pointers:** facts ≤500 chars stay crisp in recall; longer references live in attached `.md` files so they never bloat prompts.
- **Daily review & weekly tidy (human-approved):** runs on a **single** daily schedule (`daily --said`). Six days a week it performs a **daily review** of only your own messages across authorized agents (no assistant replies or tool output) to propose lasting facts or standing rules; once a week it automatically includes the full fact store for a **weekly tidy** to flag outdated, conflicting, duplicate, or oversized entries for rewrite, merge, split, or retirement. Nothing changes until you reply (e.g., “save 1 3” or “save all”) from chat or the generated local HTML checklist. With frontier models such as **Gemini Neon**, **Claude Opus 5.6**, or **GPT-6.3 Astra**, review proposals are generally trustworthy with minimal manual double-checking; `medium` reasoning effort is recommended (and no higher than `high`). Measured end-to-end agent cost (including agent system prompt, tool turns, and reasoning, on a 34-fact store): **~35K–55K** fresh input+output tokens per daily review (~100K–150K cache read; ~20K on quiet days) and **~84K** fresh input+output tokens for the weekly full-store tidy (~270K cache read) — **~300K–420K fresh tokens (~1.15M–1.6M including cache) per week**. Details: [Daily Review (中文)](docs/DAILY-REVIEW.md).

---

## Further reading & development

- [Instinct 2B CUDA profiles (`models/instinct-2b`)](models/instinct-2b/README.md) · [Full Benchmarks](benchmarks/README.en.md) · [Training Results (中文)](docs/TRAINING-RESULTS.md)
- [Installation (中文)](docs/INSTALL.md) · [User Guide (中文)](docs/USER-GUIDE.md) · [Agent Adapters (中文)](docs/AGENT-ADAPTERS.md) · [Troubleshooting (中文)](docs/TROUBLESHOOTING.md) · [Daily Review (中文)](docs/DAILY-REVIEW.md) · [Architecture (中文)](docs/ARCHITECTURE.md)

There is no PyPI release yet. To install into an existing virtual environment: `python -m pip install ".[mcp]"`. For development and tests (isolated temporary stores, no personal memory or credentials):

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

[MIT License](LICENSE) · [Third-party notices](NOTICE)
