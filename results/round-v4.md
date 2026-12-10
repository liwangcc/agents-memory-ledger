# 配方 v4 · 2026-12-09

## 冻结候选

| 任务 | run | 轮次 | dev log loss | 权重 | SHA-256 |
| --- | --- | --- | --- | --- | --- |
| 提醒 | [keep-q3r-0.6b-20261209-1](../training/runs/keep-q3r-0.6b-20261209-1) | 2 | 0.01329691 | [adapter_model.safetensors](../training/runs/keep-q3r-0.6b-20261209-1/adapter_model.safetensors) | 78e935257c975ae6f937a2a367c8661c3b1030161f811404cb58880807d5e70c |
| 召回 | [judge-q3r-0.6b-20261209-1](../training/runs/judge-q3r-0.6b-20261209-1) | 2 | 0.01917361 | [adapter_model.safetensors](../training/runs/judge-q3r-0.6b-20261209-1/adapter_model.safetensors) | e4a447093be12a63cf9a633f37741e7ef73ee4f572881e16a940064433fee4b6 |

| 任务 | 配置文件 | 配置 SHA-256 |
| --- | --- | --- |
| 提醒 | [adapter_config.json](../training/runs/keep-q3r-0.6b-20261209-1/adapter_config.json) | 6e658d44f351b173816203f9329fd3295b14e1b92a94388cd18d88260089dc7c |
| 召回 | [adapter_config.json](../training/runs/judge-q3r-0.6b-20261209-1/adapter_config.json) | e8d60c8890883457610fc632cb1d1678e5267a0204f48bb3d5700989c21280b0 |

底座 Qwen/Qwen3-Reranker-0.6B，revision `e61197ed45024b0ed8a2d74b80b4d909f1255473`。训练与延迟环境为 Windows 原生，显卡为 NVIDIA GeForce RTX 4060 Laptop GPU。

## 训练与内部 dev

| 任务 | 训练 | dev | 截断 | q/v 层覆盖 | 可训练参数 | 墙钟秒 | torch 峰值 MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| keep | 4333 | 507 | 0 | 28 × 2 | 2,293,760 | 788.4 | 1611.8 |
| judge | 23304 | 2592 | 0 | 28 × 2 | 2,293,760 | 3293.7 | 1792.2 |

提醒用时包含第 3 轮的一次暂停。r=16，alpha=16，dropout=0，bf16，AdamW，学习率 0.0002，weight decay=0，warmup=0，有效批量 16，种子 0。

| 任务 | 轮 | log loss | 正确 | 命中 | 误报 |
| --- | --- | --- | --- | --- | --- |
| keep | 1 | 0.05017596 | 499/507 | 212/219 | 1/288 |
| keep | 2 | 0.01329691 | 505/507 | 218/219 | 1/288 |
| keep | 3 | 0.02032740 | 505/507 | 219/219 | 2/288 |
| judge | 1 | 0.02058461 | 2577/2592 | 80/87 | 8/2505 |
| judge | 2 | 0.01917361 | 2572/2592 | 77/87 | 10/2505 |
| judge | 3 | 0.02817963 | 2571/2592 | 80/87 | 14/2505 |

| 冻结权重复算 | dev 条数 | 最大绝对分差 | 容差 |
| --- | --- | --- | --- |
| keep | 100 | 0 | 0.001 |
| judge | 100 | 0 | 0.001 |

提示词 SHA-256

| 模板 | SHA-256 |
| --- | --- |
| keep | ce003777cd2d189fd4e232c82a5118ce6aeeb1135a09109d0308845570b2d5d4 |
| strict | b9b57ba86281fd6353c428648d4687f373665904e5051aecf876b2dbe31b72b2 |
| generic | 530d14b8bd99d766dfcb63b6f55032c0207b9f1ee457ec40d4009f55e83c8620 |

训练记录 [train.log](../training/runs/keep-q3r-0.6b-20261209-1/train.log)（keep），[train.log](../training/runs/judge-q3r-0.6b-20261209-1/train.log)（judge）。

## 数据核对与剔除

提醒 3,376 组，4,840 行与 mixed-2 逐条相同。召回原 23,328 个训练对、2,592 个 dev 对与 mixed-2 逐条相同。剔除 `lib_05/18/a1` 至 `lib_05/18/a24` 后保留 23,304 对。该消息与 J-T/T12 查询原文相同。召回补充 0 对。dev 保留 lib_10、lib_20、lib_30。

| 归一化全文比较 | J-T 条数 | 原训练查询 / 972 | 保留训练查询 / 971 | 训练事实正文 / 648 |
| --- | --- | --- | --- | --- |
| 除 T12 的查询 | 35 | 0 | 0 | 0 |
| 全库事实正文 | 30 | 0 | 0 | 0 |

归一化为 Unicode casefold、NFC、去全部空白及 Unicode 标点。[J-T-normalized-overlap-20261209-1.json](J-T-normalized-overlap-20261209-1.json) · [v4-data.json](../training/v4-data.json) · [manifest.json](../training/runs/judge-q3r-0.6b-20261209-1/manifest.json)

剔除后逐条复核 23,304 个训练对、2,592 个 dev 对，差异均为 0。[training-data-identity-20261209.json](../training/runs/judge-q3r-0.6b-20261209-1/results/training-data-identity-20261209.json)

## 5.2 合并与未合并

| 加载方式 | J-H 命中@5 | 可答题错误全文 | 全部非答案全文 | 噪声行 | J-T 约定全文 | 混淆 |
| --- | --- | --- | --- | --- | --- | --- |
| 合并 | 148/165 | 96 | 186 | 81 | 12/25 | 4 |
| 未合并 | 148/165 | 96 | 186 | 81 | 12/25 | 4 |

| strict logit | 对数 | 最大绝对差 |
| --- | --- | --- |
| J-H | 3470 | 0.4375 |
| J-T | 360 | 0.3125 |

[section-5.2-20261209-1.json](section-5.2-20261209-1.json)

## 提醒 K-T1 至 K-T3

| 集合 | 设备 | 命中@0.5 | 误报@0.5 | 中文命中 | 中文误报 | 消息数 | p50 ms/消息 | p95 ms/消息 | torch 显存峰值 MiB | 七档阈值及逐条错误 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| K-T1 | cuda | 21/23 | 0/23 | 11/12 | 0/12 | 46 | 52.28 | 80.66 | 1175.6 | [K-T1-20261209-100810-cuda.json](../training/runs/keep-q3r-0.6b-20261209-1/results/K-T1-20261209-100810-cuda.json) |
| K-T1 | cpu | 21/23 | 0/23 | 11/12 | 0/12 | 46 | 823.97 | 2398.55 | 0.0 | [K-T1-20261209-100931-cpu.json](../training/runs/keep-q3r-0.6b-20261209-1/results/K-T1-20261209-100931-cpu.json) |
| K-T2 | cuda | 24/24 | 0/24 | 12/12 | 0/12 | 48 | 56.74 | 85.69 | 1176.8 | [K-T2-20261209-100816-cuda.json](../training/runs/keep-q3r-0.6b-20261209-1/results/K-T2-20261209-100816-cuda.json) |
| K-T2 | cpu | 24/24 | 0/24 | 12/12 | 0/12 | 48 | 847.62 | 2022.19 | 0.0 | [K-T2-20261209-101022-cpu.json](../training/runs/keep-q3r-0.6b-20261209-1/results/K-T2-20261209-101022-cpu.json) |
| K-T3 | cuda | 19/20 | 0/20 | 9/10 | 0/10 | 40 | 88.12 | 111.82 | 1176.7 | [K-T3-20261209-100821-cuda.json](../training/runs/keep-q3r-0.6b-20261209-1/results/K-T3-20261209-100821-cuda.json) |
| K-T3 | cpu | 19/20 | 0/20 | 9/10 | 0/10 | 40 | 825.46 | 873.13 | 0.0 | [K-T3-20261209-101101-cpu.json](../training/runs/keep-q3r-0.6b-20261209-1/results/K-T3-20261209-101101-cpu.json) |

| 存档对照 · 命中 / 误报 | K-T1 | K-T2 | K-T3 |
| --- | --- | --- | --- |
| 对照库 0.02 | 18 / 0 | 13 / 0 | 15 / 0 |
| 对照库加词表 | 19 / 0 | 13 / 0 | 15 / 0 |
| 千问 0.5 | 21 / 0 | 22 / 0 | 18 / 0 |
| mixed-2 GPU 0.5 | 23 / 0 | 24 / 0 | 20 / 0 |

## 召回 · 原系数

| 集合 | 模型 | 命中@5 | 可答题错误全文 | 全部非答案全文 | 噪声行 |
| --- | --- | --- | --- | --- | --- |
| J-H | 新 adapter | 151/165 | 98 | 212 | 100 |
| J-H | 未合并 recall-lora | 148/165 | 96 | 186 | 81 |
| J-H | 千问存档 | 158/165 | 61 | 163 | 94 |
| J-H | mixed-2 存档 | 148/165 | 74 | 128 | 43 |
| J-dev | 新 adapter | 127/135 | 50 | 93 | 42 |
| J-dev | 未合并 recall-lora | 123/135 | 43 | 74 | 31 |
| J-dev | 千问存档 | 131/135 | 35 | 68 | 32 |
| J-dev | mixed-2 存档 | 119/135 | 26 | 37 | 11 |

| J-T | 全部约定全文 / 25 | 全部混淆 | 去 T12 约定全文 / 24 | 去 T12 混淆 |
| --- | --- | --- | --- | --- |
| 新 adapter | 9/25 | 6 | 8/24 | 6 |
| 未合并 recall-lora | 12/25 | 4 | 11/24 | 4 |
| 千问存档 | 10/25 | 6 | — | — |
| mixed-2 存档 | 8/25 | 2 | — | — |

| Windows 原生 | 每轮约 10 对 | 测量轮数 | p50 ms | p95 ms | torch 显存峰值 MiB |
| --- | --- | --- | --- | --- | --- |
| 新 adapter | 10_strict | 30 | 149.70 | 156.42 | 1236.3 |
| 新 adapter | 6_strict_4_generic | 30 | 145.14 | 171.79 | 1236.3 |
| 未合并 recall-lora | 10_strict | 30 | 146.89 | 153.15 | 1237.6 |
| 未合并 recall-lora | 6_strict_4_generic | 30 | 137.57 | 148.48 | 1237.6 |

[J-H-20261209-101453.json](../training/runs/judge-q3r-0.6b-20261209-1/results/J-H-20261209-101453.json) · [J-T-20261209-101453.json](../training/runs/judge-q3r-0.6b-20261209-1/results/J-T-20261209-101453.json) · [J-dev-20261209-101453.json](../training/runs/judge-q3r-0.6b-20261209-1/results/J-dev-20261209-101453.json)

## 同进程切换与显存

| adapter | 样本数 | 对单独加载最大分差 | 容差 |
| --- | --- | --- | --- |
| keep | 100 | 0 | 0.001 |
| judge | 100 | 0 | 0.001 |

| 最大 strict 批 | 词法 | 实体 | 词义 | 最近 | 合计 | p50 ms | p95 ms | 测量次数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Windows 原生 | 5 | 2 | 0 | 5 | 12 | 220.92 | 228.47 | 30 |

| 同一 PID（bge-m3＋底座＋2 adapter） | torch allocated 峰值 MiB | torch reserved 峰值 MiB | nvidia-smi 进程 MiB | Windows 专用显存采样峰值 MiB | 采样间隔 ms |
| --- | --- | --- | --- | --- | --- |
| 21048 | 2331.55 | 2440.00 | [N/A] | 2566.82 | 25 |

[dual-adapter-20261209-101651.json](../training/runs/judge-q3r-0.6b-20261209-1/results/dual-adapter-20261209-101651.json)

## Claude 执行 K-A4

WSL Ubuntu，仓库根目录。输入 Claude 保管的文件绝对路径。

```bash
cd ../agents-memory-ledger
read -r -p "K-A4 file: " KA4_FILE
bash benchmarks/evaluate-acceptance.sh K-A4 training/runs/keep-q3r-0.6b-20261209-1 "$KA4_FILE"
bash benchmarks/evaluate-acceptance.sh K-A4 training/runs/mixed-q35-0.8b-20261209-2 "$KA4_FILE"
```

公开 K-T1 入口验证 2 × 46 条。K-A4 已执行 0 次。[acceptance-launcher-public-smoke-20261209.json](../training/runs/keep-q3r-0.6b-20261209-1/results/acceptance-launcher-public-smoke-20261209.json)
