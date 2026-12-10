# v3 冻结候选交接

本轮使用 Qwen3.5-0.8B-Base、整词表交叉熵、固定学习率 2e-4 和 q/v LoRA。三项训练均为种子 0、三轮。每项在自身内部 dev 上取逐样本平均对数损失最低的轮次。keep 和 mixed 的提醒数据包含 600 条 corrections。四组配方对照见训练规格 2.7。

原对照的选中轮里，run -4 有 7 条总误报，其中 5 条属于 `world_fact`。该类误报在 -4 的第 3 轮才达到 7 条。run -2 的选中轮有 7 条 `world_fact` 误报。

| run 目录 | 选中轮 | dev 损失 | dev 样本 | WSL 前 100 条最大分差 | adapter SHA-256 前 12 位 |
| --- | --- | --- | --- | --- | --- |
| [keep-q35-0.8b-20261208-6](../../keep-q35-0.8b-20261208-6/) | 3 | 0.005446 | 483 | 0 | `25e5ce7665b9` |
| [judge-q35-0.8b-20261208-1](../../judge-q35-0.8b-20261208-1/) | 3 | 0.021148 | 2592 | 0 | `639173b2ea2b` |
| [mixed-q35-0.8b-20261208-1](../../mixed-q35-0.8b-20261208-1/) | 1 | 0.031449 | 3075 | 0 | `e48f42b0d219` |

## 提醒回归

下表按 p≥0.5 统计，单元格为命中数 / 误报数。K-T1、K-T2、K-T3 的正负样本各为 23、24、20 条。每个候选的 CPU、CUDA 报告均在其 results 目录，含中文分项、逐条错误、各阈值、消息延迟和显存。

| 候选或对照 | K-T1 | K-T2 | K-T3 |
| --- | --- | --- | --- |
| keep CUDA | 22 / 0 | 24 / 1 | 19 / 0 |
| keep CPU | 22 / 0 | 24 / 1 | 19 / 0 |
| mixed CUDA | 23 / 0 | 24 / 1 | 19 / 0 |
| mixed CPU | 23 / 0 | 24 / 1 | 19 / 0 |
| 上一轮 v1 q/v CUDA（-3） | 21 / 0 | 24 / 1 | 17 / 0 |
| 现用 bge-m3 库 | 18 / 0 | 13 / 0 | 15 / 0 |
| bge-m3 库加词表 | 19 / 0 | 13 / 0 | 15 / 0 |
| 千问 decision-model | 21 / 0 | 22 / 0 | 18 / 0 |
| 归档的早期学生基准 | 22 / 0 | 24 / 0 | 17 / 0 |

| p95，毫秒/消息 | K-T1 | K-T2 | K-T3 |
| --- | --- | --- | --- |
| keep CUDA | 56.0 | 49.8 | 52.6 |
| keep CPU | 1259.0 | 1203.8 | 483.8 |
| mixed CUDA | 49.0 | 47.9 | 48.9 |
| mixed CPU | 1256.6 | 1470.5 | 569.9 |

两个候选在 K-T2 上都比现用库多 1 条误报，未达到 4.4 的提醒回归门槛。两者的 GPU p95 在三组上均低于 500 毫秒。CPU 上 keep 的 K-T1、K-T2 超出预算，mixed 的三组均超出预算。

## 召回判定

沿用侧车原系数。J-H 的命中以 165 道可答题为分母，J-T 的约定全文以 25 条为分母。延迟为 GPU 每轮 10 对、严格读法的 p95。报告另列同一轮内 6 对严格读法加 4 对宽松读法的耗时。

| 候选或对照 | J-H 命中@5 | 可答题错误全文 | 全体非答案全文 | 噪声行 | J-T 约定全文 | J-T 混淆 | p95 毫秒 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| judge | 150 | 113 | 228 | 78 | 10 | 3 | 113.5 |
| mixed | 147 | 93 | 177 | 73 | 10 | 3 | 111.1 |
| 现用 0.6B | 148 | 96 | 186 | 81 | 12 | 4 | 101.0 |
| 千问 decision-model | 158 | 61 | 163 | 94 | 10 | 6 | — |

judge 未达 4.4 的数值门槛，可答题错误全文 113（门槛 97）、J-T 约定全文 10（门槛 12）。

mixed 未达 4.4 的数值门槛，J-H 命中 147（门槛 148）、J-T 约定全文 10（门槛 12）。

keep 与 mixed 的 K-A2 留给 Claude 各执行一次。

mixed 的前 100 条均为提醒样本，另在 WSL 复算了其完整 dev。提醒和召回各自的损失差为 0、0，分类计数一致。

## Claude 在 WSL 中运行 K-A2

底座 revision 为 `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`，WSL 路径为 `~/AppData/Local/Temp/ledger-decision-20261208-92141d48/models/Qwen3.5-0.8B-Base`。训练及回归使用 Ubuntu 的 `~/ledger-training-20261208/venv/bin/python`。

在 PowerShell 输入 `wsl -d Ubuntu -u root`，然后执行以下 Bash 命令。把 K_A2 设为 Claude 保管的验收文件的实际 WSL 路径。

```bash
cd ../agents-memory-ledger
K_A2='/实际路径/K-A2.txt'
runner=training/runs/keep-q35-0.8b-20261208-6/results/evaluate-ka2.sh
bash "$runner" keep "$K_A2"
bash "$runner" mixed "$K_A2"
```

每个命令用 K-T1 预热，对 K-A2 只评分一遍，报告写入对应候选的 `results/K-A2-*-cuda.json`。脚本会在启动评分前写入该候选的 `K-A2.started`，防止重复执行。judge 的验收指标来自 J-H 和 J-T。

## 在 WSL 复核冻结的 adapter

从仓库根目录进入上述 Ubuntu 环境后，以下命令用对应 run 的 manifest 复核三个候选的底座 revision、输入文件、划分、权重哈希及前 100 条 dev 分数。每次复核在候选的 results 目录新建一份一致性报告。

```bash
cd ../agents-memory-ledger
work=~/ledger-training-20261208
py="$work/venv/bin/python"
base=~/AppData/Local/Temp/ledger-decision-20261208-92141d48/models/Qwen3.5-0.8B-Base
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export TRITON_CACHE_DIR="$work/triton" TRITON_LIBCUDA_PATH=/usr/lib/wsl/lib CUDA_HOME="$work/toolkit"
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH=/usr/lib/wsl/lib:~/daily-test/sidecar-venv/lib/python3.11/site-packages/nvidia/cu13/lib
for entry in keep:6 judge:1 mixed:1; do
  task=${entry%:*}
  run=training/runs/"$task"-q35-0.8b-20261208-"${entry#*:}"
  "$py" -u training/train.py --recipe v3 --task "$task" --base "$base" --out "$run" --verify || break
done
```
