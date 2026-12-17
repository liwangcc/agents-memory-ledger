# PrecisionMemBench：Ledger 本地实测（2026-12-17）

**结论**：在这个公开的检索精度基准上，Ledger 两档都排第二，仅次于出题方自己的 Tenure。0.6B 档单轮通过 54/77，2B INT8 档 50/77，第三名 open-knowledge-format 36/77；Hindsight 11、Mem0 9、Zep 9。会话题 0.6B 档 5/12，2B 档 4/12，其余系统最多 2/12。这个基准只看系统返回了哪些记忆，多给一条、少给一条都算这道题错，不需要答题模型。Ledger 没把握就少给的设计，在这里直接体现为分数。

PrecisionMemBench：[论文 arXiv:2605.11325](https://arxiv.org/abs/2605.11325)，[代码与题目](https://github.com/tenurehq/precisionmembench)（MIT），本次用的提交是 `61a712a1754e7d27b6dee42da32a2c214b003ece`。

## 成绩

其他系统的数字取自该仓库 `test-results/baseline/` 里提交的报告，不是我们重跑的。Ledger 的数字是本机实测，见下文“和官方榜单的差别”。

| 系统 | 单轮通过（/77） | 主动检索通过 | 平均精度 | 平均召回 | 会话题（/12） | p50 |
|---|---:|---:|---:|---:|---:|---:|
| Tenure（出题方） | 77 | 43 | 1.000 | 1.000 | 12 | 9 ms |
| **Ledger 0.6B** | **54** | **28** | **0.625** | 0.756 | **5** | 241 ms |
| **Ledger 2B INT8** | **50** | **26** | 0.549 | 0.655 | 4 | 851 ms |
| Ledger 0.6B（只用 CPU，见下文） | 55 | 29 | 0.635 | 0.748 | 6 | 1680 ms |
| open-knowledge-format | 36 | 18 | 0.469 | 0.915 | 2 | 3535 ms |
| yourmemory | 21 | 0 | 0.169 | 0.878 | 0 | 464 ms |
| atomicmemory | 16 | 5 | 0.227 | 0.542 | 0 | 164 ms |
| supermemory | 15 | 2 | 0.180 | 0.822 | 1 | 46 ms |
| Hindsight | 11 | 0 | 0.066 | 1.000 | 0 | 610 ms |
| 纯向量基线 | 11 | 0 | 0.088 | 1.000 | 0 | 72 ms |
| gbrain | 11 | 0 | 0.066 | 1.000 | 0 | 1456 ms |
| Mem0 | 9 | 0 | 0.055 | 0.988 | 0 | 61 ms |
| Zep | 9 | 0 | 0.062 | 0.661 | 0 | 146 ms |
| agentmemory / cognee | 9 | 0 | 0.055 | 0.98 左右 | 0 | — |
| a-mem | 7 | 0 | 0.054 | 0.988 | 0 | 12 ms |

“主动检索通过”指要靠查询本身找对记忆的题。其余通过的题要么只考结构规则，要么标准答案就是什么都不返回。p50 是评测脚本测到的单题构建上下文耗时。Ledger 的 p50 在 RTX 4060 Laptop 上测得，其他系统的硬件不明，只能粗看。

### 错在哪

| 系统 | 单轮题里多给的（不该给却给了） | 漏给的（该给却没给） |
|---|---:|---:|
| Hindsight | 1013 | 0 |
| open-knowledge-format | 96 | 7 |
| Ledger 0.6B | 16 | 26 |
| Ledger 2B INT8 | 15 | 33 |

按评测脚本写出的失败条目计数。Hindsight 平均每题多给约 13 条，这正是固定取前 N 条的代价。Ledger 的错主要是漏给，和它“宁可少说”的设计一致。

按类别看，Ledger 失分集中在三处：
- **过时版本排除**：0.6B 0/3，2B 1/3。单轮题把新旧版本当作互不相干的记忆分别写入，不告诉系统谁取代了谁。
- **类型路由**：0.6B 和 2B 都是 2/6。题目按 Tenure 的记忆类型出，Ledger 没有对应的类型。
- **范围区分**：0.6B 8/12，2B 7/12。Ledger 没有范围（scope）的概念。

## 0.6B 和 2B

在这个基准上，0.6B 每项都比 2B 好：多过 4 道单轮题、1 道会话题，精度和召回都更高，速度快约 3.5 倍。2B 每题平均返回 0.64 条，0.6B 是 0.74 条。2B 给得更少，但没换来更高的精度。这和仓库里召回验收集 R-A1 的结论（2B 的错误全文和空题误发明显更少）方向不同。可能的原因：PrecisionMemBench 全是英文短记忆，同义别名的题占了 23 道，而 R-A1 是中英混合的工作区事实。目前不能凭这一个基准判定哪档更好，但新装默认用 2B 之前，这一点值得再看一遍。

## 只用 CPU

官方榜单由维护者在自己的机器上用 Docker 跑，可能没有显卡；2B 档需要 CUDA，所以提交用 0.6B 档。本机用同一个接入程序、只开 CPU（`CUDA_VISIBLE_DEVICES` 置空，`SEMANTIC_DEVICE=cpu`，召回等待放到 Ledger 允许的上限 7000 毫秒）跑了一遍：单轮 55/77（主动检索 29，精度 0.635，召回 0.748），会话 6/12（精度 0.875）。召回耗时中位数 1.6 秒、最慢 2.8 秒，没有一次降级。和显卡上的 0.6B 相比，有 4 道题返回结果不同：CPU 用 32 位浮点，显卡用半精度，分数有细微差异，结果多过 1 道单轮题、1 轮会话题。报告在 `reports/*-0.6b-cpu.json`。

## 怎么接的

接入程序：`benchmarks/precisionmembench/ledger_service.py`，汇总脚本：`benchmarks/precisionmembench/summarize.py`。
- 每个 `user_id` 一个独立的 Ledger 数据目录。Ledger 是一个人的本机记忆；同一时间只开一个用户的服务，因为每个服务各自在显卡上加载模型。
- `/add` 调用 Ledger 的 `fact_store add`：内容是评测脚本给的整段文字，标题取这段文字的前 40 个字符（在空格处截断），来源记为 `said`。不加关键词，也不用 `beliefId` 当文字。
- `/search` 调用 Ledger 每轮推送的召回接口（`/v1/recall`，`source=person`，每问一个新会话），返回 Ledger 完整展示的那几条，按它自己的顺序，只按评测脚本给的 `limit` 截断。指针行（只有编号、没有正文）不算结果。
- 不处理 `scope`：Ledger 没有这个概念，和 Mem0 的接入程序一样。不实现 `/update`，会话题里的别名更新走重新写入。
- 配置是仓库默认：`recall.semantic_timeout_ms` 3000，保存提醒关闭。2B 档用 `adapter-24l-e2.safetensors`，0.6B 档用 `models/recall-lora/adapter.safetensors`。接入程序里没有任何专门为这个基准加的阈值、排序或过滤。

## 可信度核对

- 评测脚本把接入程序报错（HTTP 500）当成“什么都没返回”，这会在“应该什么都不返回”的题上白送分。所以每一轮都核对了 Ledger 服务日志：四轮（显卡上的 2B 两轮、0.6B 一轮，加上只用 CPU 的 0.6B 一轮）都是单轮 75 次召回、会话 12 次召回，和按题目算出来的次数一致，全部没有降级。test-user 的 34 条记忆每轮都确认写入，第一轮还确认了 other-user 那 1 条。后三轮的接入程序已经记录每次报错，日志里零报错；第一轮还没有这项记录，靠上面的次数核对。
- 有一轮 0.6B 作废：上一轮的接入程序进程没被结束，Windows 上两个进程同时监听了 8090 端口，请求全被旧进程接走并报错，那一轮得了 34/77、精度 0。之后接入程序改成端口被占就直接报错，并把每次 500 打进日志。这一轮的数字没有用在任何地方。
- 2B 档跑了两遍，77 道单轮题、12 道会话题的返回结果逐题完全相同（`reports/*-2b-int8-r2.json`）。

## 和官方榜单的差别

- **不是官方成绩**。官方榜单由维护者用提交的 Docker 接入程序自己跑，不收自报分数。这里是本机跑的，只用来说明 Ledger 在这套题上的位置。
- 评测脚本有一处 Windows 路径问题：`new URL(".", import.meta.url).pathname` 在 Windows 上会得到 `C:\C:\...`。本机改成了 `fileURLToPath`，只影响找配置文件，不影响打分。另外在 `providers.config.json` 里登记了 `ledger`（`waitAfterSeed: true`，等侧车索引完再开始答题）。完整改动见 `harness-local.diff`。
- 评测脚本默认 120 秒没有新结果就判超时。写入阶段包含模型冷启动，所以本机用了 `--timeout=60m`。
- 硬件：RTX 4060 Laptop。日常记忆服务一直在跑，占了约 3.3 GB 显存。
- 出题方就是榜首系统 Tenure 的作者，题目按 Tenure 的记忆模型设计（置顶事实、范围、规范名和别名、开放问题）。它的满分不能和其他系统直接比，其他系统之间可以比。

## 复现

```bash
git clone https://github.com/tenurehq/precisionmembench && cd precisionmembench
git checkout 61a712a1754e7d27b6dee42da32a2c214b003ece
git apply <本目录>/harness-local.diff && npm ci --ignore-scripts
# 另开终端，在本仓库根目录启动接入程序（PYTHONPATH=src;benchmarks）：
#   LEDGER_PMB_MODE=ledger-2b-int8（或 ledger） LEDGER_PMB_MODELS=<含 bge-m3、Qwen3-Reranker-0.6B 的目录>
#   AML_BENCH_INSTINCT=<Instinct 2B 底座> LEDGER_PMB_PYTHON=<装了 torch 的 Python> LEDGER_PMB_ROOT=<临时目录>
#   python benchmarks/precisionmembench/ledger_service.py
MEMORY_PROVIDER=ledger RESEED=true npx ava --timeout=60m src/retrieval.external.eval.test.ts
MEMORY_PROVIDER=ledger RESEED=true npx ava --timeout=60m src/session-retrieval.external.eval.test.ts
python benchmarks/precisionmembench/summarize.py <precisionmembench 目录> test-results/retrieval-report-ledger.json
```
