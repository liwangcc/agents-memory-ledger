# 使用说明

## 平时会发生什么

装好并接上 Agent 之后不需要手工操作：

- **你发消息时**，Agent 在把消息交给模型之前先问记忆服务，相关的事实被放进这一轮的上下文。寒暄、空消息、
  斜杠命令、纯确认（`ok`、`thanks`）不查。同一条事实在同一个会话里隔若干轮才会再给一次。
- **任务进行中插进去的话不召回**：Codex 运行中按回车插的话、Hermes 的「引导」和默认的回车打断，都是在指导
  正在跑的这一轮，不是新的提问，不会再塞一批事实进来。
- **这一轮用到的事实被别人改了时**，模型会被告知。服务记着每个会话最近一条消息召回了哪些事实；其中某条被别的
  Agent 或别的会话改了，模型下一次拿到工具结果时会看到一段「记忆更正」，写着它现在的版本和内容（Hermes 附在
  工具结果后面，Codex 由工具调用之后的钩子加进去）。这一轮没再调用工具的，下一条消息召回时补上。每处改动只说
  一次；这个会话自己改的、或者已经重新读过的，不说。
- **模型要记东西时**，新增直接写入，不问你。一条事实最多 500 个字符，召回时整条显示，模型不用再去读全文；更长的
  不写入，模型会被要求只存结论、拆成几条各自能读懂的事实，或者写成文件、让事实指向它（见下面「长内容写成文件，
  事实指向它」）。之前存进去、超过 500 字的事实保留原样，召回时只显示前 500 字，下次改写时要拆短。
- **让模型主动存**。服务在工具说明的开头告诉每个 Agent 什么时候该存：你说了偏好或规则、做了决定、纠正了它、
  讲了关于你自己或项目的事实，或者一项工作有了以后还要接着用的结果；并说明新增不需要批准、存错了能改、拿不准
  就标成推断。你的话里带有「记住」「以后」「一律」「不要再」「决定」这类词时，召回内容旁边还会加一句提醒，
  让它当轮就存、不用先问你。诊断信息里有提醒的次数和各 Agent 新增的条数，能看出哪个模型还是不爱存。
- **工具说明是精简过的**。模型看到的 `fact_store` 只有什么时候存、日常用的几个动作各一行、每个参数几个词，
  大约是完整说明的一半。所有动作和参数都还能用；完整说明由 `help` 动作按需给出，调用写错了的地方由报错直接
  说明该怎么改。
- **模型要改写、结束、合并或删除事实时**，Agent 的界面里会出现一次确认，写明具体改了什么。你不点同意就不执行。
  确认先说是哪个 Agent 要做什么（例如「Hermes 想修改一条记忆（#2）」），再分两行写原来和改成的内容；事实超过
  200 字、只改了一部分时，只显示改动的那一段（每处改动都在里面），再附上这条记忆的开头。删除会列出要删的每条
  正文，连同以前并入它们、会一起删掉的那几条；批量删除列前 20 条，其余只列编号。默认英文，设置页可改成中文
  （`approvals.language`）。
- **两个 Agent 改同一条事实时**按乐观锁处理：每条事实有版本号，模型看到事实的地方都带着它（召回的每一行写在
  编号后的方括号里，如 `#12 [0.8 v1835]`；读取和写入的结果里是 `version_id`、`version_ids`）。按编号改事实时，
  模型必须在调用里写明它读的是哪一版（`fact_store` 的 `expect`），服务只按这个比。先写的生效；另一个是照着
  旧版本改的，会被直接拒绝（不弹确认，什么都不写），同时拿到这条事实现在的内容和版本，在新内容上再提修改，
  那时你再确认。没写版本的同样被拒、拿到现在的内容和版本。已经弹出确认、你也点了同意、但这期间事实又变了的，
  同样拒绝。服务不会自动把两份改动合并。每个版本都留在历史里，记着是哪个 Agent 写的。模型带没带、带得对不对，
  诊断报告里有计数（`optimistic_lock`）。

  这层保护的边界：
  - 之前存进去、超过 500 字的事实，召回时只显示前 500 字。模型可能只看到了开头，召回行里给它的仍是这一版的
    版本号，照它写入不会被拒。
  - 只改标签或类别不换版本号（引擎在当前版本上原地改），所以别人只改了这两样时，照旧版本改正文不会被拒；
    预览之后才改的，仍由确认绑定的内容拦住。
  - 确认框引用旧文本和新文本的开头；改动更靠后时只引用不同区间的两端。区间中间的改动不显示，也没法从
    区间的长度看出来（改动前后长度可以一样），长事实的改写要自己核对。
  - 实体名的改名、合并没有版本比较，只核对确认框里的那句话（名字引用到 40 个字符）。
- **服务**在第一个 Agent 需要时自己启动，最后一个 Agent 离开约一分钟后自己退出。事实库一直在磁盘上。

Hermes 和 Codex 读写的是同一个库：在一边记下的事，另一边下一轮就能召回。每条事实的每个版本都记着是哪个
Agent 写的。

## 命令

每条命令输出 JSON。`--data-dir` 省略时用环境变量 `AGENTS_MEMORY_LEDGER_DIR`，再没有就用默认数据目录。

| 命令 | 作用 |
|---|---|
| `agents-memory-ledger setup` | 首次设置：目录、事实库（可迁移）、适配器、读写验证；带 `--semantic-python` 时开启语义召回并实测等待时间 |
| `agents-memory-ledger status` | 服务、事实库、语义侧、在线的 Agent |
| `agents-memory-ledger doctor` | 哪里不对，以及对应的修复命令；`--fix` 自动修能安全自动修的 |
| `agents-memory-ledger ui` | 在浏览器里打开设置页 |
| `agents-memory-ledger recall "一句话"` | 这句话会召回什么、用了多久 |
| `agents-memory-ledger config` | 生效的设置和警告；`--init` 写一份默认的 `memory.toml`；`--set 名称 值` 改一项（可重复），服务下次启动生效 |
| `agents-memory-ledger logs -n 50` | 服务日志的最后几行 |
| `agents-memory-ledger service start` / `stop` / `run` | 后台启动 / 停止并等待 / 在当前终端前台运行 |
| `agents-memory-ledger agents list` | 两端登记了没有，现在谁连着 |
| `agents-memory-ledger agents install codex` 或 `hermes` | 登记适配器，重复执行即修复。Hermes 可加 `--tools mcp`（默认）或 `--tools plugin`，见 [AGENT-ADAPTERS.md](AGENT-ADAPTERS.md#hermes) |
| `agents-memory-ledger agents remove codex`、`hermes` 或 `bridge` | 移除登记；`bridge` 是旧的 `hermes_shared_memory` |
| `agents-memory-ledger migrate` | 把现有事实库迁进数据目录，见 [MIGRATION.md](MIGRATION.md) |
| `agents-memory-ledger stats <库文件>` | 各表行数，只读，不含正文 |
| `agents-memory-ledger backup <库文件> --out <目录>` | 可恢复的备份 |
| `agents-memory-ledger restore <备份> <库文件>` | 把备份放回去（先停服务） |

退出码：0 成功，1 失败，2 用法错误，3 `service run` 发现已有实例，4 `doctor` 发现错误，或 `setup` 要开的语义
召回没有开成（事实库和适配器照常设置好了）。

## 设置页

`agents-memory-ledger ui` 启动服务并在浏览器里打开一个只在本机能访问的页面。页面开着时服务不会闲置退出。

| 页签 | 内容 |
|---|---|
| 概览 | 版本、事实数量、语义召回状态、在线的 Agent、配置警告 |
| 召回 | 输入一句话看会召回什么：最终命中，词法、语义、精排各阶段有没有运行，降级的原因 |
| Agent | Codex 和 Hermes 的登记状态，一键安装或修复 |
| 模型 | 向量模型和精排的开关、侧车现在的状态、召回等它多久 |
| 审批 | 哪些写入要问、批准的有效期 |
| 分区 | 当前只有共享分区 |
| 数据 | 库文件、各表行数、一键备份、迁移记录 |
| 诊断 | `doctor` 的结果和一键修复、日志、复制诊断报告 |
| 设置 | 常用设置，保存到 `memory.toml` |

页面不显示令牌，备份按钮不导出事实正文。「召回」页会显示命中的事实正文，那是你自己的数据。设置保存后要
`agents-memory-ledger service stop`，由下一个客户端用新设置启动服务；页面需要重新用 `agents-memory-ledger ui` 打开，因为
令牌每次启动都换。

## 数据目录

默认位置：Windows `%LOCALAPPDATA%\AgentsMemoryLedger`，macOS `~/Library/Application Support/AgentsMemoryLedger`，Linux
`~/.local/share/agents-memory-ledger`。

| 文件 | 是什么 |
|---|---|
| `memory_store.db` | 事实库 |
| `memory.toml` | 设置。没有这个文件时全部用默认值 |
| `backups/` | `backup` 和迁移生成的备份 |
| `logs/service.log` | 服务日志：请求行和计数，没有事实正文、提示词和令牌 |
| `logs/sidecar.log`、`sidecar-cache/` | 服务启动的语义侧车的输出，和它的向量缓存（可以删，会重建） |
| `migration-report.json` | 迁移记录 |
| `agents.json` | 从这个数据目录给哪些 Agent 装过适配器。`doctor` 靠它判断登记是被别的工具弄丢了，还是本来就没装 |
| `service.json`、`service.token` | 服务运行时的地址和令牌，停止时删除 |
| `service.lock` | 保证一个数据目录只有一个服务 |

## 配置

`memory.toml` 里的路径可以写绝对路径，或相对数据目录。默认值是日常版的行为。不认识的键会给警告；这一版
兑现不了的值直接报错。任何一项都可以用环境变量覆盖，例如 `AGENTS_MEMORY_LEDGER__LIFECYCLE__IDLE_SECONDS=300`。

| 设置 | 默认 | 说明 |
|---|---|---|
| `service.port` | `"auto"` | 8797，被占用时自动换。客户端从 `service.json` 读，不用自己配 |
| `storage.database` | `memory_store.db` | 事实库位置 |
| `storage.journal_mode` | `wal` | 只影响新建的库；已有的库保持原样 |
| `recall.enabled` | `true` | 提交前召回的总开关 |
| `recall.repeat_turns` | `6` | 同一条事实隔多少轮才再给 |
| `recall.min_trust` | `0.3` | 低于这个可信度不召回 |
| `recall.max_tokens` | `0` | 召回内容的 token 预算，0 是不设 |
| `recall.trivial_prompts` | `skip` | `recall` 表示不跳过寒暄和确认 |
| `recall.unverified_turns` | `recall` | 宿主没说是不是人开的一轮（Codex 的每一轮，没打补丁的 Hermes 里认不出是后台的轮次）照常召回；`refuse` 表示只为宿主担保是人发的消息召回，没打补丁的 Hermes 和 Codex 就不再自动召回（见 [ARCHITECTURE.md](ARCHITECTURE.md#一次召回)） |
| `recall.semantic_timeout_ms` | `400` | 召回等语义侧车多久，毫秒，最多 7000。CPU 上要调大，见[语义召回](#语义召回) |
| `models.embedding.mode` | `off` | `local` 表示用本机侧车做语义召回 |
| `models.embedding.url` | `auto` | 侧车地址，`auto` 是 `http://127.0.0.1:8791`。只接受本机地址 |
| `models.embedding.command` | 空 | 启动侧车的命令。写了之后由服务启动和停止侧车，见[语义召回](#语义召回) |
| `models.embedding.model` | `models/bge-m3` | 向量模型目录，服务启动侧车时用 |
| `models.reranker.enabled` / `model` | `false` / 空 | 复核精排和它的模型目录 |
| `lifecycle.idle_seconds` | `60` | 没有客户端多久后服务退出 |
| `lifecycle.heartbeat_seconds` / `stale_after_seconds` | `10` / `30` | 客户端心跳间隔，多久没心跳算掉线 |
| `approvals.token_seconds` | `600` | 一次确认最长可以等多久 |
| `approvals.language` | `en` | 确认弹窗的文字：`en` 英文、`zh` 中文。设置页的「确认弹窗的语言」改的就是它，重启服务后生效 |
| `[engine]` | 空 | 引擎的其他设置原样传入，如 `catalog_enabled`、`semantic_tau`、`write_gate` |

读了但暂不生效的（写了会有一条警告）：`models.embedding.idle_unload_seconds`、`models.reranker.cpu_strategy`、
`adapters.*`、`storage.backup_before_migration`。只接受一个取值、写别的值直接报错的：
`recall.max_facts = 5`（引擎每轮固定最多 5 条词法事实，加语义最多 7 条；想压缩召回内容用 `recall.max_tokens`）、
`approvals.mode = "inherit-host"`、`approvals.batch_delete = "one-confirmation"`、`partitions.mode = "shared"`。

## 语义召回

默认只有词法召回。语义召回靠一个带向量模型的侧车进程：消息和事实没有相同的词、但意思相近时，由它找出来
（比如用英文问一条中文记下的事）。这一版**不下载模型**，但服务替你启动和停止侧车。

### 开启

需要两样东西：一个独立的模型 Python 环境（安装与设备匹配的 [PyTorch](https://pytorch.org/get-started/locally/)、`sentence-transformers`），以及已经下载到本机的模型目录。模型从 [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) 和可选的 [Qwen/Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) 下载。安装 Hugging Face CLI 后，可用 `hf download BAAI/bge-m3 --local-dir ./models/bge-m3` 和 `hf download Qwen/Qwen3-Reranker-0.6B --local-dir ./models/qwen3-reranker-0.6b`。下面把示例路径换成自己的下载目录和解释器：

上面下载的是 **Qwen 官方原版**。要使用记忆复核微调版，见[下载底座、合并 LoRA 并启用](../models/recall-lora/README.zh-CN.md)；已有官方底座不必重复下载。

```powershell
agents-memory-ledger setup --semantic-python C:\Example\ModelEnv\Scripts\python.exe --embedding-model C:\Example\Models\bge-m3
# 同时开复核精排（建议只在有 CUDA 显卡时开）：
agents-memory-ledger setup --semantic-python C:\Example\ModelEnv\Scripts\python.exe --embedding-model C:\Example\Models\bge-m3 --reranker-model C:\Example\Models\qwen3-reranker-0.6b
```

它依次做这几件事：

1. 检查模型目录，把设置写进 `memory.toml`（等同于下面手写的那一段）。
2. 启动服务和侧车，等模型加载完，报告它跑在什么设备上（`cuda`、`cpu` 或 `mps`）。
3. 先让侧车把库里的事实索引完（迁移来的库第一次要一会儿），再**实测**：隔开发三次语义查找，取最慢的一次；
   开了精排再测一次精排，读库里最近的事实，最多 5 条（一轮召回最多给这么多）。新建的空库里读的是 `setup`
   自己写入的那条探针事实，并按这一次的样本线性估算一轮 5 条要多久（探针很短，真实的长事实会更慢）。
4. 和召回的等待时间比。等不及就把 `recall.semantic_timeout_ms` 调到实测值的一倍半；连上限也等不及的那一项
   直接关掉。精排没有事实可读、测不了的时候（空库又带了 `--no-write-test`）也关掉，并在 `next` 里说明怎么再开。
5. 停掉服务，让下一个客户端用新设置启动它。

结果在输出的 `models` 里。`models.semantic_recall` 和 `models.reranker` 是最后写在 `memory.toml` 里的状态，
`models.sidecar` 是过程：

| `models.sidecar` 的键 | 含义 |
|---|---|
| `state` | 侧车的状态，在等模型加载结束、开始等索引之前取的，所以成功时也可能显示 `indexing` |
| `loaded` | 侧车加载完模型、在为这个库服务 |
| `calibrated` | 向量查找实测到了一个数。侧车没在规定时间里回答不算实测到：那时什么都不改，`problem` 里说明 |
| `device` | 模型跑在什么设备上 |
| `measured` | 实测数字以毫秒为单位。`lookup_ms` 是查找耗时，`wait_ms` 是当时的等待时间。精排相关字段有 `judge_facts`（读了几条事实，0 表示空库未测）、`judge_ms`、`judge_turn_ms`（估算成一轮 5 条）和 `judge_wait_ms`。测试请求发给这个库的侧车后，等满 10 秒仍未收到完整答复，`judge_ms` 为 `null`，精排被关掉。身份核对失败、请求发送失败、连接中途断开或收到 HTTP 错误状态时，省略 `judge_ms` 并保留精排设置，原因见 `said`。索引还没建完时，`index_lacks` 给出缺少的条数 |
| `said` | 同样内容的文字说明。在预算内、什么都不用改的时候也有 |
| `written` | 因此改写的设置；没有要改的就是空的 |
| `wait_ms` | 现在写在 `memory.toml` 里的等待时间。`setup` 结束时已经停掉服务，下一次启动用的就是它 |
| `problem` | 没做成的原因。有这一项时命令的退出码是 4 |

退出码 0：语义召回已按实测的设置启用（精排可能被关掉了，看 `written` 和 `said`）。退出码 4：侧车没有在服务
（比如那个 Python 里没有 `torch`）、还在加载模型、还在给库建索引，或者查找没有得到回答——总之没有实测到。
这时事实库和适配器已经设置好，语义召回的配置按你要求的写着、没有被改动或关掉，等待时间还是原来的值；
过一会儿跑 `agents-memory-ledger doctor`，它实测到之后会给出该设多少。

`setup` 的等待分三段，各算各的，不是整条命令的时限：等模型加载最多三分钟；等侧车把库索引完再最多
三分钟（迁移来的大库在 CPU 上要几分钟）；然后是实测本身，三次查找每次最多等 10 秒，开了精排再加一次。
命令结束前还会再跑一遍 `doctor`，所以整条命令比这三段加起来还要长一些。

对已经在用的数据目录重复执行是安全的：事实库不动，适配器重新登记一遍。不想动适配器加 `--no-agents`，
不想写入探针加 `--no-write-test`。

等同的手写配置：

```toml
[recall]
semantic_timeout_ms = 400                                      # 召回等侧车多久，毫秒，最多 7000

[models.embedding]
mode = "local"
model = "C:\\Example\\Models\\bge-m3"                                   # 模型目录，绝对路径或相对数据目录
command = ["C:\\Example\\ModelEnv\\Scripts\\python.exe", "-I", "-B", "-u", "{server}"]   # {server} 是本程序自带的侧车脚本
url = "http://127.0.0.1:8793"                                  # 可选；默认 8791。只能是本机地址

[models.reranker]                                              # 可选：复核精排
enabled = true
model = "C:\\Example\\Models\\qwen3-reranker-0.6b"
```

单改一项不用打开文件：`agents-memory-ledger config --set recall.semantic_timeout_ms 3000`，然后
`agents-memory-ledger service stop` 让服务用新值重启。

### 等待时间，和 CPU 上能做到什么

召回发生在消息交给模型之前，Agent 最多等它 8 秒（Codex 的钩子和 Hermes 都是）。所以召回等侧车的时间有
上限 7000 毫秒，默认 400 毫秒；精排至少给 1500 毫秒。侧车没在这段时间里答完，这一轮就只用词法，对话照常。

7000 是这项设置能填的最大值，不是「召回一定在 8 秒内完成」的保证：服务冷启动、对侧车的健康检查、几个
请求排队都另外占时间。`setup` 写的是实测值的一倍半，离上限通常很远。实测用的是一条约 200 字符的问句；
消息越长查找越慢，特别长的消息在 CPU 上可能超时，那一轮退回词法并标 `timeout`。

| 设备 | 向量查找 | 精排 | 建议 |
|---|---|---|---|
| CUDA 显卡 | 约 0.1 秒 | 约 0.2–0.3 秒 | 默认等待时间就够，两项都可以开 |
| CPU | 约 0.4–2.5 秒，看核数和线程 | 约 6 秒起，事实多时更久 | 只开向量查找，等待时间用 `setup` 实测的值；**不要开精排** |

表里的数字是在一台笔记本（RTX 4060 Laptop，CPU 不限线程和限 1、4 线程）上测的。真实库（130 条，事实比测试用的
长得多）上开精排，一轮召回约 0.8–0.9 秒：精排读召回块里的事实和余弦最近的 5 条，各读一遍（实测中位数 0.79 秒、
p90 1.03 秒），再用另一种读法复核没给全文的最近 4 条，用来排块后面的指针（每轮多读约 2 对，估计多 0.1 秒）。没有
CUDA 时只读最近的 1 条，指针按余弦排。关精排约 0.2 秒。依据见 `tests/JUDGE-PAIRS-OFFLINE.md`。CPU 上的向量查找超过默认的
400 毫秒，不调等待时间就**每一轮都超时**，语义召回形同没开；`setup` 和 `doctor` 都会测出来并告诉你该设
多少。CPU 上的精排读一条事实就要 3 秒左右，一轮超过 Agent 肯等的 8 秒，这一版不承诺它能用：`setup` 测到
会直接关掉，`doctor` 测到会建议关掉。调大等待时间的代价是侧车答得慢或卡住时，每条消息在交给模型之前最多
多等这么久。

`doctor` 每次都会说出实测值（`models.speed`，在预算内时是一条说明）。CPU 上一次查找的耗时本身有波动
（同一台机器 300 到 700 毫秒都见过），所以实测取隔开的三次里最慢的。

### 状态

`agents-memory-ledger status` 的 `semantic`、设置页的「概览」和「模型」显示侧车现在的状态。**「开启」说的是配置，
「可用」说的是侧车现在能不能服务**，两者分开显示：

| `state` | 含义 | 召回 |
|---|---|---|
| `off` | 没开语义召回 | 词法 |
| `starting` | 服务启动的侧车在加载模型（CPU 上 bge-m3 二三十秒，第一次更久） | 词法，标降级 |
| `ready` | 侧车在为这个库服务 | 语义可用 |
| `indexing` | 同上，但开了精排、索引还没建完（侧车每 2 秒索引 4 条，每次召回前再索引最多 8 条） | 语义可用，精排还看不到没索引的事实，这样的一轮标降级 |
| `failed` | 服务启动的侧车退出了，或模型没加载成功 | 词法，标降级；看 `logs\sidecar.log` |
| `absent` | 地址上没有侧车，服务也没有启动它 | 词法，标降级 |
| `foreign` | 地址上的侧车索引的是别的库，或不说明是哪个库 | 不使用它，词法，标降级 |
| `incompatible` | 地址上的侧车在健康应答里报告了这个库的标识，答完就断开连接 | 仍有健康检查；停止查找、精排和索引请求，召回只用词法并标记降级；`doctor` 给出该用哪个脚本启动 |

同一处还有：`enabled`（配置开了语义召回）、`judge`（配置开了精排）、`judge_loaded`（侧车现在真的加载了
精排模型）、`device`、`facts_indexed` / `facts`（已索引和库里的事实数）、`degraded`（最近一次用到语义的
召回有降级；之后一次成功的查找会把它清掉，查到零条也算成功）、`store_id`（这个库的标识）。

每次召回的结果里有 `stages`（词法、语义、精排各自是 `ran` 已运行、`skipped` 这条消息不需要、`failed`
没成功、`off` 未开启）和 `degraded_reason`（`timeout` 超时、`starting`、`indexing` 精排读的索引还缺事实、
`foreign`、`failed`、`unavailable` 侧车不可用、`invalid_answer` 侧车的精排应答用不了、`no_judge` 侧车没加载
精排模型、`judge_paused` 精排上次失败后暂停中）。设置页的「召回」页签显示这两项。

降级按这一轮算：这一轮有语义或精排的活要干、却没干成，才算。一句寒暄或很短的话本来就不做语义查找，
即使侧车坏着、精排在暂停，也不标降级。

### 侧车的生命周期

- 服务启动时把侧车一起拉起，让它索引这个数据目录的库；服务停止时把它停掉，模型随之卸载。
- 新写入的事实在一两秒内被索引：开着精排时由侧车自己在后台做，并且每次召回前再补一次，所以刚记下的事
  马上就能按意思召回；没开精排时由服务在两次请求之间让侧车去做。
- 服务被强杀时，侧车发现服务进程不在了，约一分钟后自己退出。
- 想指定设备，在启动服务的环境里设 `SEMANTIC_DEVICE=cuda`（或 `cpu`、`mps`）。
- 侧车的输出在 `<数据目录>\logs\sidecar.log`。

`url` 那个地址上已经有侧车在应答时，服务不会再起一个，也不会去停它；**只有它说明自己索引的就是这个库时
召回才用它**，否则状态是 `foreign`、召回只用词法。日常版的侧车默认占着 8791：迁移期间给新的换一个端口
（`agents-memory-ledger config --set models.embedding.url http://127.0.0.1:8793`），或先停掉日常版的侧车。

不写 `command` 时服务不管侧车的启停。自己启动本程序自带的侧车脚本需要四个环境变量：`SEMANTIC_DB`（库文件）、
`SEMANTIC_STORE_ID`（服务运行时 `agents-memory-ledger status` 里的 `semantic.store_id`）、`SEMANTIC_PORT`、
`SEMANTIC_MODEL`（模型目录）。脚本是安装目录里的 `agents_memory_ledger/sidecar_server.py`（就是配置里 `{server}`
代表的那个），这是受支持的启动方式。规则本身是：服务先在一个连接上问侧车「你索引的是哪个库」，再在
**同一个连接**上发请求，这样请求不可能落到别的库的侧车上；所以侧车必须报告这个库的标识，并且答完之后
保持连接。每答一次就断开的侧车（比如日常版的）仍会被问到身份，但不会收到查找、精排和索引这三种请求，
状态显示为 `incompatible`。

## 只留一套记忆

一个 Agent 里同时开着它自带的记忆和这个账本，模型就有两个地方可以存事实，存一半、漏一半。建议把自带的记忆关掉，事实只进
账本。服务也会告诉模型这一点：MCP 服务器的说明和给 Hermes 的系统提示里都写着「要记的放在这里，不放进别的记忆功能」。
`doctor` 发现 Codex 或 Hermes 自带的记忆开着时会给出警告和关法。

| Agent | 自带的记忆 | 怎么关 |
|---|---|---|
| Codex | `memories` 特性（默认关，开过才有） | `config.toml` 的 `[features]` 下 `memories = false`，或在 Codex 的设置里关掉，然后重启 |
| Hermes | `MEMORY.md`、`USER.md`，**设了记忆提供者也一直开着** | 先把两个文件里的内容存进账本，再对同一档案执行 `hermes config set memory.memory_enabled false` 和 `hermes config set memory.user_profile_enabled false`，然后重启；两项都关掉，Hermes 才不再给模型它自带的 `memory` 工具 |
| OpenCode | `home_memory` 特性（默认关） | 保持关闭 |
| DeepSeek Harness | 没有自带的长期记忆 | 不用管 |
| Claude Code | 自动记忆 | 双钩子安装不会更改 Claude Code 自带记忆的设置 |

`AGENTS.md`、`CLAUDE.md` 这类文件是给模型的工作规则，不算记忆，不用关；只是别把事实写进去。

**常驻记忆：每次会话都带着的那几条。** 普通事实要等你的话和它有关才会被召回；对所有工作都适用的规则和偏好（「提交
信息一律用英文」「回答用中文」），以及你是谁，得一直在场才管用。这些放在常驻记忆里。

- 它是一段纯文本，一行一条，最多 1375 个字符（和 Hermes 的 `USER.md` 一样大），存在数据目录的 `standing.md` 里。
- 你来写：设置页（`agents-memory-ledger ui`）的「常驻记忆」一页，或者直接用编辑器改那个文件。
- Agent 只能往里加一条，只限你明确说出的、对所有工作都适用的规则或偏好，或者你是谁；每次都要你确认。它不能改、
  不能删，写满了也只能告诉你，由你在设置页里腾地方。只和某个项目、某件事有关的，照常存成事实。
- 每个 Agent 在每次会话的第一条消息时拿到它；你改过之后，正在进行的会话在下一条消息时拿到新的；会话很长时隔一段
  会再给一次。Hermes 是放进系统提示词里。
- 用 Hermes 的话，这就是所有 Agent 共用的 `USER.md`。把原来 `USER.md` 里的内容搬到这里之后，就可以按 `doctor` 的
  提示把 Hermes 自带的那份关掉，不用两处都留。

**长内容写成文件，事实指向它。** 一条事实最多 500 字。笔记、方案、日志这类长内容，模型用它自己的文件工具写成一个
文件，再存一条事实指向它：事实里写这是哪个项目或主题的文档、讲什么、做什么用，并登记文件的路径。超过 500 字被拒
时，服务也会这样提示模型。

- 文件可以放在任何位置：一般放在它所属的项目里；不属于哪个项目的，可以放在数据目录的 `documents` 文件夹。
- 文件本身就是文档，只有这一份。读、搜、改都由模型用它自己的工具直接操作文件，和它平时改文件一样；有没有权限、
  要不要先问你，由 Agent 自己的权限设置决定。
- 服务对这些文件不读、不写、不删，只看文件还在不在、最后一次修改是什么时候。事实库里存的是位置，不是内容。
- 召回这条事实时，后面带着文件路径（`+document <路径>`），模型拿到路径就能去读。文件名会自动成为这条事实的
  关键词，所以按文件名也能搜到、召回到它。
- 文件被改了（不管是谁、用什么改的），召回过这条事实的会话会收到一段「记忆更正」，告诉它文档变了。
- 文件不见了（删了或挪走了），模型在下一次召回时会被告知一次，由它来问你：文件挪到哪了（让事实指向新位置），还是
  不要这个指向了（事实本身保留）。`doctor` 在处理之前一直会报这一条。
- 删除（forget）事实时，只去掉指向，文件不动。带有文件指向的事实不能被合并掉，要先把指向挪到留下的那条上。
- 备份库文件不包含这些文档：它们在各自的位置，按你平时备份文件的办法备份。

**每条事实有一个名字。** 名字是对这条事实最准确的几个词（最多 40 字），比如「复习计划」「妈妈的生日」，由模型写入时
用 `title` 给出，存成这条事实的第一个关键词。新增事实必须带名字：不带的不写入，服务会告诉模型补上再发一次。

- 这条规则出现之前存进去的事实没有名字，照常召回、照常修改；模型下次给它 `title` 时才有名字。
- 名字始终排在关键词第一位。之后换关键词（`update`）或改说明（`change` 会清掉旧关键词），名字都留着；要改名字，
  得在写入时给一个新的 `title`，旧名字留作普通关键词。
- 召回块下面的指针和事实目录里（`#编号=标签` 那些行）：事实够短的，直接显示事实本身，模型不用再读；长的显示它的
  名字，例如 `#12=复习计划`；指向文档的在行尾加 `+document`。没有名字的旧事实照原来的办法显示。

## 备份

```powershell
agents-memory-ledger backup "<数据目录>\memory_store.db" --out <备份目录>
```

服务开着也可以备份。恢复见 [MIGRATION.md](MIGRATION.md#回滚) 的最后一段。

## 这一版的限制

- **分区是预留的**，所有 Agent 共用一个库。
- **数据目录里的文件沿用目录权限。** 令牌文件单独限制成只有你能读，但事实库本身谁能读写取决于目录。
  这一版不收紧目录权限；`doctor` 发现别的账户或沙箱能访问时会列一条说明，不算警告。
- **事实目录默认关闭**，迁移也不会把它从 Hermes 的设置里带过来。要用就在 `memory.toml` 的 `[engine]` 里设
  `catalog_enabled = true`。
- **Hermes 桌面端的记忆面板是空的**（那是日常版插件的功能），用 `agents-memory-ledger ui` 代替。
- **没有提交前钩子的 Agent 不会自动召回**，要靠模型自己调用 `recall` 工具。
- Codex 的确认是「接受／拒绝」。在「完全访问」（审批策略 `never`）下 Codex 什么都不问，记忆的改写和删除也直接执行：
  工具调用前钩子告诉适配器这次调用不问人，日志记 `decided_by=host_policy`，旧版本留在历史里。这个钩子没装或没在
  `/hooks` 里信任时，Codex 会拒绝这类写入，表现为「没有获批」。
- Hermes 默认从 MCP 服务器拿记忆工具，改写和删除的确认是一个「是／否」的问题。适配器最多等 280 秒，
  Hermes 的界面可能更早超时。超时算不同意。Hermes 全自动时（`--yolo`、`/yolo`、桌面端「Approvals: off」）
  不问，直接执行，日志记 `decided_by=host_policy`，旧版本留在历史里。
  `--tools plugin`（插件自己提供工具）需要带审批补丁的 Hermes，官方版本下改写和删除会被拒绝。
- OpenCode 2 在 Windows 2.4.3 上已验证发现插件、连接 MCP、首轮召回、轮中更正及改写／删除审批。审批使用隔离库和确定性模型替身；桌面端未实测。
  改写和删除走 OpenCode 的权限提示：终端只显示工具名，看不到改动内容；启用自动批准后免问放行，日志记 `decided_by=host_policy`。
- DeepSeek Harness（dsh）的适配已在 0.2.2-rc.5 的 Web 上验收，轮中更正也已用真实模型验证（子代理未在实机上测）；dsh 是开发者预览，升级后要复核。改写和删除走 dsh 的
  审批卡片，审批策略为 `never` 时不问、直接执行。记忆工具由插件按发起调用的会话执行，同时开几个会话也各算各的。
- ZCode 和 WorkBuddy 也能使用记忆增删改查。「完全访问」下，ZCode 仍用客户端表单确认，WorkBuddy 仍用 Windows 本地弹窗确认。各端对比见 [交互体验兼容性一览](INTERACTION-COMPATIBILITY.md)。
