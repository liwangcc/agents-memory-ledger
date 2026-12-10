# 2026-12-09 提醒模型写手与去重对照

数据与判定口径冻结在提交 `87bf777`。[候选数据清单](../training/keeping/writer-comparison-20261209.json) · [判定口径原文](../training/keeping/writer-criteria-20261209.md) · [逐项数据校验](../training/keeping/writer-audit-20261209.json)

## 数据

| 提醒数据 | 句数 | keep | plain | 同标签近孪生 | SHA-256 |
| --- | --- | --- | --- | --- | --- |
| sentences.jsonl | 4000 | 1600 | 2400 | 2203/4000（55.1%） | `8f17c11ef43030e8bc0770ed00f921560a5f80fed1fa76a12f61007c0c54dc03` |
| sentences-dedup-20261209.jsonl | 2394 | 803 | 1591 | 0/2394（0.00%） | `a989252782078c3eaa72b9a3b89d86e19638d0c57fabf5ce9bf110c6ff94f3ad` |
| corrections.jsonl | 600 | 300 | 300 | 0/600（0.00%） | `0d9259e86c0bd1f668c41f0c43916ff56639d541cda389a7173609fba0b44845` |
| paired-20261209.jsonl | 240 | 120 | 120 | 0/240（0.00%） | `fc11e45b749c4b3bfc35a0454cd89a65b6f2fcc9e801c500f634c6e98d580abe` |
| supplement-20261209-gpt.jsonl | 400 | 200 | 200 | 0/400（0.00%） | `56d04f3f8f727fee0ce54edeb1eaa219ca9a021bd05611cd19c8a0d0a36f511e` |
| supplement-20261209-qwen.jsonl | 400 | 200 | 200 | 0/400（0.00%） | `c41dc77ddaaca3cc630d498fceda128ab43df8bb5debeb3ca77d87b14d99563b` |

写手说明 94 行，SHA-256 `47e36ceadb23f04cddeb1d2e5e3d3f884157f0248881317d0d61593ece0124e3`。G 为 GPT（Codex）独立撰写，Q 为 Hermes 报告的 `qwen4-max`，交稿回执与原始文件 SHA-256 一致。

| 硬性校验 | G | Q |
| --- | --- | --- |
| 合法 JSONL 行数 | 400/400 | 400/400 |
| 编号 1–200 的成对样本 | 200/200 | 200/200 |
| 每对 keep/plain 各一条 | 200/200 | 200/200 |
| 每对同语言 | 200/200 | 200/200 |
| world_fact / fact_user+fact_project / turn_instruction / put_off / just_happened / result | 80/80/80/80/40/40 | 80/80/80/80/40/40 |
| 单行文本 | 400/400 | 400/400 |
| 同标签近孪生率，上限 3% | 0.0% | 0.0% |

| 描述指标 | G | Q |
| --- | --- | --- |
| 语言（中文/英文/混合） | 200 / 140 / 60 | 200 / 140 / 60 |
| 相同标签与开头最多重复句数 | 2 | 4 |
| 第一/二/三组不同领域数 | 80 / 80 / 40 | 40 / 40 / 40 |
| 第一/二/三组单领域最多对数 | 1 / 1 / 1 | 2 / 2 / 1 |
| 中文字符长度（最小/平均/最大） | 12 / 19.43 / 29 | 13 / 21.77 / 41 |
| 英文词长度（最小/平均/最大） | 8 / 12.61 / 17 | 7 / 12.36 / 21 |
| 混合字符长度（最小/平均/最大） | 17 / 23.83 / 32 | 14 / 25.92 / 44 |
| 超长或过短句数 | 0 | 0 |

## 去重与切分

按原文件顺序，仅与同标签已保留句比较，使用 near_twins.grams 计算字符三连片段 Jaccard，达到 0.5 即丢弃。删除 1,606 句，保留 **2,394** 句，其中 keep **803**、plain **1,591**，keep/correction **66**、plain/question **181**。五项均与预定计数相同。

原三份沿用 V4 的成对分组、字符 5-gram Jaccard ≥0.6 和组哈希留出，4,333 句训练、507 句 dev。D 和 DGQ 对保留行继承原始 ID 和分组归属。两份补充按写手分别分组并在所有使用该份数据的候选中复用。跨候选同时出现在训练和 dev 的归一化提醒句为 **0**。

## 训练与内部 dev

| 候选 | 提醒训练 | 提醒 dev | 召回训练 | 召回 dev | 选轮 | 训练墙钟秒 |
| --- | --- | --- | --- | --- | --- | --- |
| V4 | 4333 | 507 | 0 | 0 | 2 | 788.4 |
| D | 2928 | 306 | 0 | 0 | 3 | 377.0 |
| G | 4689 | 551 | 0 | 0 | 2 | 558.4 |
| Q | 4699 | 541 | 0 | 0 | 3 | 558.2 |
| GQ | 5055 | 585 | 0 | 0 | 2 | 599.6 |
| DGQ | 3650 | 384 | 0 | 0 | 2 | 431.8 |
| R8 | 5055 | 585 | 23304 | 2592 | 2 | 3435.5 |

在每轮结束后用全部内部 dev 样本等权平均对数损失选轮。R8 按 mixed-2 同时计算两项任务的损失，召回训练剔除了 lib_05/18/a1 至 a24。

| 候选 | 轮次 | 总 dev 对数损失 | 提醒 dev 对数损失 | 提醒命中 | 提醒误报 | R8 召回命中 | R8 召回误报 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V4 | 1 | 0.05017596 | 0.05017596 | 212/219 | 1/288 | — | — |
| V4 | 2（选中） | 0.01329691 | 0.01329691 | 218/219 | 1/288 | — | — |
| V4 | 3 | 0.02032740 | 0.02032740 | 219/219 | 2/288 | — | — |
| D | 1 | 0.05848988 | 0.05848988 | 116/117 | 4/189 | — | — |
| D | 2 | 0.03570433 | 0.03570433 | 114/117 | 1/189 | — | — |
| D | 3（选中） | 0.03029416 | 0.03029416 | 116/117 | 1/189 | — | — |
| G | 1 | 0.05871790 | 0.05871790 | 235/241 | 4/310 | — | — |
| G | 2（选中） | 0.03937682 | 0.03937682 | 240/241 | 11/310 | — | — |
| G | 3 | 0.05156886 | 0.05156886 | 233/241 | 2/310 | — | — |
| Q | 1 | 0.05702485 | 0.05702485 | 227/236 | 4/305 | — | — |
| Q | 2 | 0.02771258 | 0.02771258 | 234/236 | 4/305 | — | — |
| Q | 3（选中） | 0.02144957 | 0.02144957 | 233/236 | 2/305 | — | — |
| GQ | 1 | 0.07046235 | 0.07046235 | 254/258 | 12/327 | — | — |
| GQ | 2（选中） | 0.04831848 | 0.04831848 | 252/258 | 3/327 | — | — |
| GQ | 3 | 0.07709765 | 0.07709765 | 243/258 | 1/327 | — | — |
| DGQ | 1 | 0.10962575 | 0.10962575 | 149/156 | 3/228 | — | — |
| DGQ | 2（选中） | 0.05034943 | 0.05034943 | 152/156 | 3/228 | — | — |
| DGQ | 3 | 0.06550489 | 0.06550489 | 155/156 | 7/228 | — | — |
| R8 | 1 | 0.03591652 | 0.09395233 | 248/258 | 10/327 | 78/87 | 14/2505 |
| R8 | 2（选中） | 0.03077003 | 0.06824531 | 244/258 | 0/327 | 73/87 | 4/2505 |
| R8 | 3 | 0.04688157 | 0.13034789 | 236/258 | 1/327 | 76/87 | 15/2505 |

## 公开回归

每格依次是命中、误报、GPU p95（毫秒/消息），阈值 p ≥ 0.5。V4 为已有冻结归档。0.6B 的主表使用 Windows 原生，R8 在复算环节停止，回归栏留空。

| 候选 | K-T1 | K-T2 | K-T3 |
| --- | --- | --- | --- |
| V4 | 21/23，0/23，80.66 | 24/24，0/24，85.69 | 19/20，0/20，111.82 |
| D | 22/23，0/23，62.37 | 24/24，0/24，58.45 | 19/20，0/20，64.90 |
| G | 21/23，0/23，53.23 | 24/24，0/24，55.71 | 20/20，0/20，56.69 |
| Q | 22/23，0/23，56.31 | 24/24，0/24，64.77 | 18/20，0/20，51.71 |
| GQ | 22/23，0/23，53.82 | 24/24，0/24，49.76 | 19/20，0/20，56.34 |
| DGQ | 22/23，0/23，51.23 | 24/24，0/24，51.73 | 19/20，0/20，59.73 |
| R8 | — | — | — |

公开回归上，D 比 V4 在 K-T1 多命中 1 条，K-T2、K-T3 的命中一致；DGQ 和 GQ 三项均相同。G 与 Q 合计分别命中 65/67 和 64/67。五个 0.6B 候选在三份公开集上均为 0/67 误报。

## 冻结清单

所有新候选均使用本机 RTX 4060 Laptop GPU，训练一次完成。入口栏中的 46/46 表示成功评分的公开消息数。

| 候选 | run 路径 | adapter SHA-256 | dev 前 100 最大分差 | 公开 K-T1 验收入口 |
| --- | --- | --- | --- | --- |
| V4 | [keep-q3r-0.6b-20261209-1](../training/runs/keep-q3r-0.6b-20261209-1) | `78e935257c975ae6f937a2a367c8661c3b1030161f811404cb58880807d5e70c` | Windows 0 | 既有对照 |
| D | [keep-q3r-0.6b-20261209-2](../training/runs/keep-q3r-0.6b-20261209-2) | `9cf5b187e95e6c60997cbf60a219b02e19d098a51222c24e902804928e8c3202` | Windows 0 | [通过 46/46](../training/runs/keep-q3r-0.6b-20261209-2/results/public-entry/K-T1-20261209-122150-cuda.json) |
| G | [keep-q3r-0.6b-20261209-3](../training/runs/keep-q3r-0.6b-20261209-3) | `8c3795eb75d484035e0b7d27c3fa9d78c3b771a5df057142995f41013027f45c` | Windows 0 | [通过 46/46](../training/runs/keep-q3r-0.6b-20261209-3/results/public-entry/K-T1-20261209-123218-cuda.json) |
| Q | [keep-q3r-0.6b-20261209-4](../training/runs/keep-q3r-0.6b-20261209-4) | `d49fa15e20dd3fb82a2e629710335df274ef66a33e678d23da0785541b218851` | Windows 0 | [通过 46/46](../training/runs/keep-q3r-0.6b-20261209-4/results/public-entry/K-T1-20261209-124244-cuda.json) |
| GQ | [keep-q3r-0.6b-20261209-5](../training/runs/keep-q3r-0.6b-20261209-5) | `2f1e044da58070ccf9df9f712c6e639eab399863a205171e77198ead15ea7db6` | Windows 0 | [通过 46/46](../training/runs/keep-q3r-0.6b-20261209-5/results/public-entry/K-T1-20261209-125351-cuda.json) |
| DGQ | [keep-q3r-0.6b-20261209-6](../training/runs/keep-q3r-0.6b-20261209-6) | `ffc04c1195e241bcc02485901fdd4d735005a02002b7dfb154e22c0f82a76de5` | Windows 0 | [通过 46/46](../training/runs/keep-q3r-0.6b-20261209-6/results/public-entry/K-T1-20261209-130212-cuda.json) |
| R8 | [mixed-q35-0.8b-20261209-3](../training/runs/mixed-q35-0.8b-20261209-3) | `4b566f0615c836ccb2b7aafe16cbf881aba5ad737bfa0d04b998572dbecadbf7` | Linux 0 / Windows 0.0014727252 | 未执行（复算超限） |

## Claude 的验收命令

在 WSL 仓库根目录执行。每行末尾的空引号填入 Claude 保管的对应文件绝对路径。K-A3、K-A4 完成后按预定口径确定争取上线的候选，K-A5 对各冻结候选只评分一次。

**D**

```bash
bash benchmarks/evaluate-acceptance.sh K-A3 training/runs/keep-q3r-0.6b-20261209-2 ""
bash benchmarks/evaluate-acceptance.sh K-A4 training/runs/keep-q3r-0.6b-20261209-2 ""
bash benchmarks/evaluate-acceptance.sh K-A5 training/runs/keep-q3r-0.6b-20261209-2 ""
```

**G**

```bash
bash benchmarks/evaluate-acceptance.sh K-A3 training/runs/keep-q3r-0.6b-20261209-3 ""
bash benchmarks/evaluate-acceptance.sh K-A4 training/runs/keep-q3r-0.6b-20261209-3 ""
bash benchmarks/evaluate-acceptance.sh K-A5 training/runs/keep-q3r-0.6b-20261209-3 ""
```

**Q**

```bash
bash benchmarks/evaluate-acceptance.sh K-A3 training/runs/keep-q3r-0.6b-20261209-4 ""
bash benchmarks/evaluate-acceptance.sh K-A4 training/runs/keep-q3r-0.6b-20261209-4 ""
bash benchmarks/evaluate-acceptance.sh K-A5 training/runs/keep-q3r-0.6b-20261209-4 ""
```

**GQ**

```bash
bash benchmarks/evaluate-acceptance.sh K-A3 training/runs/keep-q3r-0.6b-20261209-5 ""
bash benchmarks/evaluate-acceptance.sh K-A4 training/runs/keep-q3r-0.6b-20261209-5 ""
bash benchmarks/evaluate-acceptance.sh K-A5 training/runs/keep-q3r-0.6b-20261209-5 ""
```

**DGQ**

```bash
bash benchmarks/evaluate-acceptance.sh K-A3 training/runs/keep-q3r-0.6b-20261209-6 ""
bash benchmarks/evaluate-acceptance.sh K-A4 training/runs/keep-q3r-0.6b-20261209-6 ""
bash benchmarks/evaluate-acceptance.sh K-A5 training/runs/keep-q3r-0.6b-20261209-6 ""
```

**R8**（本轮暂停执行，以下三条仅留作交接）

```bash
bash benchmarks/evaluate-acceptance.sh K-A3 training/runs/mixed-q35-0.8b-20261209-3 ""
bash benchmarks/evaluate-acceptance.sh K-A4 training/runs/mixed-q35-0.8b-20261209-3 ""
bash benchmarks/evaluate-acceptance.sh K-A5 training/runs/mixed-q35-0.8b-20261209-3 ""
```

## 未做与不确定项

- K-A3、K-A4、K-A5 本次均执行 0 次。去重收益、写手差异、争取上线的候选及上线验收均待 Claude 独立执行。
- 补充数据与验收集的完全相同数及相似度 ≥0.75 的计数待 Claude 训练后核对。出现匹配时，使用该份数据的候选须按预定规则作废并剔除重训。
- 本轮 CPU 回归 0 次。
- R8 的 WSL 冻结复算为 0。Windows 原生 GPU 的 100 条中有 2 条超过 0.001，最大绝对分差 0.001472725231。WSL 使用 FLA / causal-conv1d 加速实现，Windows 日志显示使用 torch 回退实现。差异的具体原因未定位。依约在此停止，R8 的 K-T1 至 K-T3、公开入口验证、Windows K-T1 延迟及显存均未执行。[WSL 复算](../training/runs/mixed-q35-0.8b-20261209-3/results/dev-consistency-Linux-1796842796197533643.json) · [Windows 复算](../training/runs/mixed-q35-0.8b-20261209-3/results/dev-consistency-Windows-1796842818594434300.json)
