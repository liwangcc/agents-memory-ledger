# Recall, Resource, and External Benchmark Evidence

**English** | [简体中文](README.md)

We keep four groups of measurements strictly separate:
1. **External 3-way 100-query comparison on Ledger 0.1.0** vs. upstream Holographic `v0.30.1` (including its native `bge-m3` z-score outlier gate) and Obsidian Vault + Standing MOC (via Hermes CLI);
2. **End-to-end 10 real engineering tasks** buried inside 60 memories (No-Memory vs. Ledger Push vs. Obsidian Pull on the same Hermes CLI model);
3. **Ledger 0.1.0 model-free loopback smoke test** (8 facts, 12 queries);
4. **Historical 618-row predecessor comparison** and **LoRA training/holdout results** (`recall-lora`, `keep-lora`).

## Check each query for regressions

Run the first command on the baseline and the second on the candidate. Keep the fixture, models, device and repeat count fixed. Live measurements require `psutil`. The third command compares saved receipts offline.

```bash
python benchmarks/run.py --fixture benchmarks/synthetic-semantic.json --repeats 3 > before.json
python benchmarks/run.py --fixture benchmarks/synthetic-semantic.json --repeats 3 --baseline before.json > after.json
python benchmarks/run.py --fixture benchmarks/synthetic-semantic.json --verify after.json --baseline before.json
```

These commands use lexical recall. To exercise CUDA second-pass scoring, add the full model arguments to both live runs and repeat with [the two-hop fixture](synthetic-two-hop.json). It includes three queries with two targets each, three direct lookups and three same-name distractors.

`--baseline` checks the fixture hash, query order, mode and repeats. It reports the round, query and fact IDs and exits with a failure if a target disappears or drops in rank, a new non-target fact appears or a previously unseen non-target pointer appears. A target pointer may become a full result. Use identical weights for both runs, as receipts do not hash the models.

The published `summary` still reports first-round accuracy and timings across all rounds. The comparison uses every round, including full results after the fifth and pointers when recorded by the baseline. Older receipts cover only the first five full results.

---

## 1. External 3-Way Comparison on 100 Queries (Ledger vs. Holographic vs. Obsidian)

The 100% synthetic bilingual & distractor suite ([`synthetic-semantic.json`](synthetic-semantic.json)) holds **30 fictional engineering rules**, **60 positive queries** (mixing named project questions and zero-lexical-overlap cross-lingual paraphrases), and **40 negative queries** (including general CS distractors that share technical terms with stored facts). All runs executed on Windows + NVIDIA RTX 4060 Laptop GPU:

- **Agents' Memory Ledger `0.1.0`** ([`run.py`](run.py)): isolated temporary stores over the real loopback HTTP service (lexical-only, `bge-m3` only, and full dual-LoRA stack).
- **Upstream Holographic `v0.30.1`** ([`run_holographic.py`](run_holographic.py)): unmodified upstream provider (commit `76689f95`), tested with lexical-only AND with native `embeddings: on` + z-score outlier gate (`z_bar(N, margin=1.0)`) backed by the **exact same local `bge-m3`**.
- **Obsidian Vault + Standing MOC** ([`run_obsidian.py`](run_obsidian.py)): modeled after mainstream X (Karpathy LLM Wiki), YouTube (MOC + `CLAUDE.md`), and Douyin/Bilibili tutorials — two Markdown folders (`notes/engineering/`, `notes/operations/`, 30 notes with YAML frontmatter & `[[wikilinks]]`) + standing `index.md` MOC (`826` tokens/turn), driven by **Hermes CLI** (`deepseek-v4.1-flash-1017`, `--reasoning none`, isolated `--ignore-rules -t file`).

| System (same 30 facts, 100 queries) | Hit@5 (/60) | Item Precision / SNR | Token Signal Density | Non-target facts | False alarms (/40) | Retrieval P50 / P95 | Memory token overhead / query | Extra tool calls | Local RAM / VRAM | Receipt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Ledger Full Dual-LoRA (CUDA)** | **60 / 60 (100.0%)** | **88.2% (7.50:1)** | **50.0%** | **8** | **8 / 40** *(32/40 = 0 tok)* | **140.8 / 165.8 ms** | **~29 tokens** | **0** | 264.1 MiB / 2.37 GiB | [JSON](results/windows-semantic-bench-full.json) |
| Ledger `bge-m3` only (CUDA) | 57 / 60 (95.0%) | 72.2% (2.59:1) | 41.4% | 22 | 18 / 40 | 52.4 / 71.8 ms | ~33 tokens | **0** | 205.3 MiB / 1.21 GiB | [JSON](results/windows-semantic-bench-embedding.json) |
| Ledger lexical-only | 42 / 60 (70.0%) | 68.9% (2.21:1) | 39.6% | 19 | 15 / 40 | 24.6 / 29.9 ms | ~26 tokens | **0** | 98.4 MiB / 0 | [JSON](results/windows-semantic-bench-lexical.json) |
| Upstream Holographic `v0.30.1` + `bge-m3` outlier gate (same kw) | 49 / 60 (81.7%) | 70.0% (2.33:1) | 40.1% | 21 | 17 / 40 | 29.6 / 50.0 ms *(in-proc+HTTP)* | ~29 tokens | **0** | ~1.2 GiB VRAM | [JSON](results/windows-semantic-bench-holographic-emb-kw.json) |
| Upstream Holographic `v0.30.1` + `bge-m3` outlier gate (no kw) | 49 / 60 (81.7%) | 72.1% (2.58:1) | 41.3% | 19 | 15 / 40 | 30.3 / 54.0 ms *(in-proc+HTTP)* | ~29 tokens | **0** | ~1.2 GiB VRAM | [JSON](results/windows-semantic-bench-holographic-emb-nokw.json) |
| Upstream Holographic `v0.30.1` lexical (same kw) | 42 / 60 (70.0%) | 68.9% (2.21:1) | 39.6% | 19 | 15 / 40 | 3.7 / 5.8 ms *(in-proc)* | ~26 tokens | **0** | in-process | [JSON](results/windows-semantic-bench-holographic-kw.json) |
| Upstream Holographic `v0.30.1` lexical (no kw) | 42 / 60 (70.0%) | 71.2% (2.47:1) | 40.9% | 17 | 13 / 40 | 3.6 / 5.4 ms *(in-proc)* | ~25 tokens | **0** | in-process | [JSON](results/windows-semantic-bench-holographic-nokw.json) |
| Obsidian + Standing MOC *(Hermes CLI)* | 59 / 60 (98.3%) | 98.3% *(reads only; +2,940 MOC lines)* | **0.34%** *(1.7% MOC only)* | 1 read | 1 / 40 reads *(40/40 get MOC)* | **6,726 / 8,207 ms** *(when reading)* | **+4,192 net input tok** *(881,896 total)* | **63** | 0 *(cloud LLM)* | [JSON](results/windows-semantic-bench-obsidian-hermes.json) |

**Accounting & methodology notes for Obsidian:**
- Hermes no-memory baseline input: `4,458` tokens; standing MOC (`index.md` + `CLAUDE.md`): `826` tokens (`cl100k_base`) on **every** turn (`82,600` standing MOC tokens / `2,940` irrelevant catalog lines across 100 turns, including all 40 negative turns).
- Total net extra input tokens across 100 turns: `419,228` (in this single-turn test, API prefix caching covered `834,944` input reads; in real multi-turn chats each extra tool round-trip still re-sends the growing conversation history and adds multi-second latency).
- End-to-end turn latency for Obsidian: P50 `8,410 ms` / P95 `11,400 ms`.
- **Pull vs. push upper-bound bias:** because Obsidian relies on the LLM *actively deciding* to inspect notes, clean single-question benchmarks (`-t file` only, zero code/log clutter) represent an optimistic upper bound; in complex coding sessions models often forget to check the vault, whereas Ledger and Holographic push relevant facts deterministically before every turn.

### Reproduction commands

```bash
# Ledger (lexical vs. full dual-LoRA)
python benchmarks/run.py --fixture benchmarks/synthetic-semantic.json --repeats 1 > lexical.json
python benchmarks/run.py --fixture benchmarks/synthetic-semantic.json --repeats 1 \
  --semantic-python <model-python> --embedding-model <bge-m3-dir> \
  --reranker-model <qwen3-base-dir> \
  --reranker-adapter models/recall-lora/adapter.safetensors \
  --reminder-adapter models/keep-lora > full.json
python benchmarks/run.py --fixture benchmarks/synthetic-semantic.json --verify benchmarks/results/windows-semantic-bench-full.json

# Upstream Holographic v0.30.1 (lexical / native BGE-M3 outlier gate)
python benchmarks/run_holographic.py --fixture benchmarks/synthetic-semantic.json > holo-kw.json
python benchmarks/run_holographic.py --fixture benchmarks/synthetic-semantic.json --embedding-model <bge-m3-dir> > holo-emb-kw.json
python benchmarks/run_holographic.py --fixture benchmarks/synthetic-semantic.json --embedding-model <bge-m3-dir> --no-keywords > holo-emb-nokw.json

# Obsidian Vault + Standing MOC (requires Hermes CLI)
python benchmarks/run_obsidian.py --fixture benchmarks/synthetic-semantic.json --hermes hermes --workers 4 --out obsidian.json
```

---

## 2. End-to-End Real Task Execution (60 Buried Facts, 10 Unguessable Tasks)

[`real-tasks.json`](real-tasks.json) buries 10 unique, non-guessable project rules (DB port `55432`, dark canvas `#1E1D1B`, bucket `archive-ro` + `02:00` + `30` days, `Mailpit:1025`, Slack `#inc-bridge` + `15` min / `48` h, DLQ `dlq-urgent` + depth `50`, `tests/golden` + `UPDATE_GOLDEN=1`, Friday `16:00` freeze, `Okabe-Ito` palette, `20`-min hardware-key timeout) inside **60 fictional facts**, and runs all 10 config/code tasks end-to-end on the **same Hermes CLI model** (`deepseek-v4.1-flash-1017`, `--reasoning none`):

| Arm (60 buried facts, 10 real tasks) | Tasks passed | Memory lookup P50 | End-to-end turn P50 | Total time (10 tasks) | Total tokens (10 tasks) | Avg tokens / task | Receipt |
|---|---:|---:|---:|---:|---:|---:|---|
| No-Memory baseline | 1 / 10 (10%) | — | 5.51 s | 108.9 s | 44,673 | 4,467 | [JSON](results/windows-real-tasks-comparison.json) |
| **Ledger Full Dual-LoRA (Push)** | **10 / 10 (100%)** | **0.20 s** | **5.56 s** | **70.2 s** | **48,557** *(+8.7%)* | **4,856** | [JSON](results/windows-real-tasks-comparison.json) |
| Obsidian 60-note MOC (Pull, 1,466-tok MOC) | 10 / 10 (100%) | **6.28 s** *(31.5×)* | **8.62 s** *(+55%)* | 89.5 s | **124,760** *(2.57×)* | **12,476** | [JSON](results/windows-real-tasks-comparison.json) |

```bash
python benchmarks/run_real_tasks.py --hermes hermes \
  --semantic-python <model-python> --embedding-model <bge-m3-dir> \
  --reranker-model <qwen3-base-dir> \
  --reranker-adapter models/recall-lora/adapter.safetensors \
  --reminder-adapter models/keep-lora --out real-tasks.json
```

---

## 3. Ledger 0.1.0 Model-Free Loopback Smoke Test

[`synthetic.json`](synthetic.json) (8 fictional facts, 10 positive queries, 2 negative queries, 10 repeats = 120 serial recalls on Windows / i7-12650H / Python 3.14.6 / lexical-only):
- **Hit@5:** 10 / 10 · **Negative outputs:** 0 / 2 · **Non-target facts:** 0
- **Warm P50 / P95:** 15.059 ms / 26.821 ms · **Cold start:** 835.429 ms · **Peak service RSS:** 89.85 MiB ([receipt](results/windows-lexical.json))

---

## 4. Larger Held-Out & Historical Benchmarks (`recall-lora` & `keep-lora`)

- **`J-H` 360-row held-out set** (165 answerable + 195 negative, current threshold `KEEP=0.20`): **147 / 165 (89.1%) Hit@5**, **0** targets lost (4 moved to pointer lines), wrong full-text facts cut **72% (`97 → 27`)**, noise rows cut **62% (`81 → 31`)** ([receipt](results/keep-threshold-J-H.json)).
- **618-row historical predecessor comparison** (300 answerable, vs. Holographic v0.31.4 with same keywords): **244/300 (81.3%) → 276/300 (92.0%)**, non-target facts **1,004 → 365 (-63.6%)** ([original receipt](https://github.com/liwangcc/hermes-optimization/blob/9305d5112f2b461d1a4704db269a670638a56924/memory/recall-race/finetune/receipts/subset-618.txt)).
- **`keep-lora` reminder holdouts** (100 unseen messages each): **K-A5** **50/50** hit, **3/50** false alarms (vs. built-in **29/50** hit, **14/50** false alarms); **K-A6** (every message contains a trigger word) **49/50** hit, **2/50** false alarms (vs. **50/50** false alarms for word list alone). See [Chinese full benchmark notes](README.md) and [training results (中文)](../docs/TRAINING-RESULTS.md).
