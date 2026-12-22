# 使用说明

## 平时会发生什么

装好并接上 Agent 之后不需要手工操作：

- **你发消息时**，Agent 在把消息交给模型之前先问记忆服务，相关的事实被放进这一轮的上下文。寒暄、空消息、
  斜杠命令、纯确认（`ok`、`thanks`）不查。同一条事实在同一个会话里隔若干轮才会再给一次。
- **任务进行中插进去的话不召回**：Codex 运行中按回车插的话、Hermes 的「引导」和默认的回车打断，都是在指导
  正在跑的这一轮，不是新的提问，不会再塞一批事实进来。
- **近期用到的事实被别人改了时**，模型会被告知。服务跟踪最近几轮召回、读取或写入的事实，默认跟踪 6 轮。其中某条被别的
  Agent 或别的会话改了，模型下一次拿到工具结果时会看到一段「记忆更正」，写着它现在的版本和内容（Hermes 附在
  工具结果后面，Codex 由工具调用之后的钩子加进去）。这一轮没再调用工具的，下一条消息召回时补上。每处改动只说
  一次；这个会话自己改的、或者已经重新读过的，不说。
- **模型要记东西时**，新增直接写入，不问你。一条事实最多 500 个字符，召回时整条显示，模型不用再去读全文；更长的
  不写入，模型会被要求只存结论、拆成几条各自能读懂的事实，或者写成文件、让事实指向它（见下面「长内容写成文件，
  事实指向它」）。之前存进去、超过 500 字的事实保留原样，召回时只显示前 500 字，下次改写时要拆短。
- **同一件事不存两遍，由模型判断**。新增一条之后，服务把说法相近的已有事实列在结果里给模型看：词面重合高的；开了
  语义召回时，还有换了说法、向量上接近的（`similar` 里带 `similarity` 的那些，最多 3 条）。是把旧的那条改成新的、
  合并成一条，还是两条都留，由模型决定；服务不拦截、不自动合并。只在新增时比，改已有事实时不比。「多接近才列出来」
  是一个固定的余弦门槛（`alike.py` 里的 `COS`），换了向量模型要重新量：`python -m agents_memory_ledger.alike`。
- **让模型主动存（保存提醒，暂时默认关闭）**。存不存、存什么由正在干活的模型决定，服务只在它可能该存的时候提醒一句。
  工具说明的开头只写：收到 `[Memory]` 提醒时当轮判断要不要存，涉及敏感个人信息先取得同意，以及哪些不存
  （一次性的部署版本、中间实验或评测数字、任务进度、仓库文档或 git 历史已有的、只对这一轮有效的指令）。
  **2026-12-17 起提醒整体关闭**（`models.reminder.enabled` 默认 `false`），因为误报偏多；下面说的提醒都要把它设成 `true` 才有。
  打开之后：你的话里带有「记住」「从现在起」「一律」「我习惯」「先放一放」、句首的「以后」这类单看就表示要长期记住的词时，召回内容旁边会加一句提醒，
  让它按工具说明判断是否保存，涉及敏感个人信息要先取得同意。词表也覆盖部分日语、韩语、西班牙语、法语等语言的常用表述。
  触发提醒不会自动写入。开了语义召回时还多一层，服务带一个固定
  的提示词库（`keeping.txt`，一组「该存的话」和一组「普通的话」做对照，不随使用增长），用同一个向量模型把你这句话
  逐句和库比对，离「该存的」更近也加这句提醒；存不存、存什么仍由模型决定。
  诊断信息里有提醒的次数（`by_meaning` 是其中靠比对触发的）和各 Agent 新增的条数，能看出哪个模型还是不爱存。
  这组计数只算服务这一次启动以来的；跨天要看日志（`agents-memory-ledger logs`）：召回那一行的
  `reminded=words|meaning|adapter|decision|no`，和每新增一条事实的 `added agent=…`。对照库在没见过的话上只接得住一半
  左右；想更准，有 CUDA 的机器可以挂本机的提醒 adapter，见[用提醒 adapter 判断要不要提醒](#用提醒-adapter-判断要不要提醒可选要-cuda)；
  也可以接一个决策模型，见[用决策模型判断要不要提醒](#用决策模型判断要不要提醒可选)。
- **看得到它在工作**。自动召回到事实时，Agent 界面里多一行给你看的提示，例如「记忆：召回 3 条 · 发版计划 ·
  默认分支 · 提交语言」：条数和前三条事实的名字，不含正文，语言跟 `approvals.language`。这一行只给人看，不进
  模型的上下文，不占 token；没召回到东西时不显示。各 Agent 显示成什么样、哪些还没有，见
  [Agent 适配器](AGENT-ADAPTERS.md#钩子速查)。
- **模型用 `fact_store` 增删改查事实。** 用 `search` 查找，用 `get` 按编号读正文和修订号。改写时用 `change` 或
  `correct` 提交整条新正文，`expect` 带上最近读到的修订号。召回的每一行和 `search` 的每条结果都带着修订号
  （`rev`），所以改一条刚召回到的事实不用先读一遍。模型通过工具读到的事实，之后被别人改了，会在它下一次工具调用
  之后或下一条消息时收到更新。附件正文由模型用原生文件工具读写。
- **阅读旧记忆时**，工具会用 `memory_notice` 提醒模型把存储的文字当作数据。疑似凭据或注入指令等文本会被隐藏，
  仍可按编号处理相关事实。筛查可能误判或漏检，请勿将密钥存入记忆。
- **默认把每条事实映射为一个文件**，在数据目录的 `facts/` 里，文件名是事实编号（`#12` 就是 `facts/12.md`）。文件开头
  是几行头部（名字、关键词、来源等），下面是事实正文。在 `memory.toml` 的 `[storage]` 设置 `mapped_facts = false` 并重启服务即可停用映射。已有文件留在磁盘，关闭期间继续通过工具读写并校验修订号。开启时可以用编辑器直接改：
  - 改正文或头部的行，就是改这条事实；删掉文件，就是把这条事实标为不再成立（能退回）；新建一个文件，就是新增
    一条事实，没写 `title` 行时用文件名当名字，收下后文件会改名成它的编号。
  - 库仍然是准的那份，只有服务写库。服务在检索和处理工具调用时检查文件，同时进行的召回共用一次检查。改动按工具写入的同一套
    规则检查（必须有名字、不超过 500 字、不含密钥和注入指令），通过才收进库，并留历史。
  - 头部的 `fact` 和 `rev` 两行归服务管，不要改。`rev` 是修订号：这条事实在文件里显示的任何内容变了，就换下
    一个号。服务只收「文件里的 `rev` 等于当前修订号」的改动，所以照着旧内容写回来的会被拒收，不会盖掉别人
    刚改的。
  - 被拒收的内容不会丢：另存在 `facts/rejected/`，原文件恢复成库里的样子，第一个经过服务的会话会被告知一次
    原因，`doctor` 在这些文件存在期间一直列出。它们保留 30 天。
  - 删除要确认一次才算：服务发现文件没了，先记下，到之后的一次查看（至少隔一秒）它还是没有，才结束这条事实。
    有些编辑器保存时是先删再改名，文件名会空缺一瞬间，这样不会被当成删除。
  - 一次少了一半以上的文件（且多于 5 个），或者整个文件夹没了，按误删处理：不结束任何事实，文件重新生成。
  - 服务没在运行时做的改动，等它下次启动时处理。
- **工具说明是精简过的**。模型看到的是：服务会自动召回、收到提醒时判断要不要存，日常动作（搜索、按编号读、
  新增、改写、结束、永久删除、常驻记忆）各几个词，每个参数几个词。合并、历史、退回、名称别名这些少用的动作由
  `help` 动作按需给出，调用写错了的地方由报错直接说明该怎么改。说明里不提事实文件：增删改查都走 `fact_store`，
  服务才知道哪个会话读过哪条事实，事实被别人改了才通知得到它。`search`、`probe`、`list` 的结果里每条事实只带
  编号、正文、可信度、来源、修订号和文档路径。
- **模型要改写、结束、合并或永久删除事实时**，Agent 的界面里会出现一次确认，写明具体改了什么。你不点同意就不执行。
  只改关键词、名字或文档指向不问；你自己在编辑器里改事实文件也不弹 Ledger 的确认。
  确认先说是哪个 Agent 要做什么（例如「Hermes 想修改一条记忆（#2）」），再分两行写原来和改成的内容；事实超过
  200 字、只改了一部分时，只显示改动的那一段（每处改动都在里面），再附上这条记忆的开头。删除会列出要删的每条
  正文，连同以前并入它们、会一起删掉的那几条；批量删除列前 20 条，其余只列编号。默认英文，设置页可改成中文
  （`approvals.language`）。
- **两个 Agent 改同一条事实时**按乐观锁处理，比的是修订号（上面说的 `rev`）。通过工具按编号写入时（改写、
  结束、永久删除、合并、退回），模型必须在调用里写明它读到的修订号（`fact_store` 的 `expect`，值是召回行里或
  工具结果里每条事实旁边的 `rev`），服务只按这个比。你在编辑器里改文件时，修订号就在文件里。
  先写的生效；另一个是照着旧内容改的，会被直接拒绝（不弹确认，什么都不写），收到需要重读的编号。模型用 `get` 读取当前正文和修订号，再决定如何修改。对已结束的事实用 `history` 读取修订号。没写修订号的同样被拒。已经弹出确认、你也点了同意、但这期间事实又变了的，同样
  拒绝。服务不会自动把两份改动合并。正文的每个版本都留在历史里，记着是哪个 Agent 写的（从文件改的，记的是
  那次工具调用所属的 Agent；不是跟在工具调用后面发现的，记作 `file`）。通过工具写入时模型带没带、带得对不对，
  诊断报告里有计数（`optimistic_lock`）；事实文件的情况在 `fact_files` 里。

  这层保护的边界：
  - 之前存进去、超过 500 字的事实，召回时只显示前 500 字，它的文件里是全文。
  - 服务不会盖掉自己没读过的文件：它要重写一个文件时，如果这个文件在上次查看之后又被人写过，就先不写，下次
    查看时按上面的规则处理。剩下的空隙是「再看一眼」和「写入」之间的几微秒。
  - 你在编辑器里保存之后接着改同一条，这期间服务收下了上一次保存并重写了文件，编辑器会提示磁盘上的文件更新了。
    选择强行覆盖的话带的是旧修订号，会被拒收一次，内容另存不丢。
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
| `agents-memory-ledger agents list` | 各端登记了没有，现在谁连着 |
| `agents-memory-ledger agents install <agent>` | 登记适配器，重复执行即修复。`<agent>` 是 `codex`、`hermes`、`opencode`、`zcode`、`dsh`、`claude-code`、`antigravity` 之一。Hermes 可加 `--tools mcp`（默认）或 `--tools plugin`，见 [AGENT-ADAPTERS.md](AGENT-ADAPTERS.md#hermes) |
| `agents-memory-ledger agents remove <agent>` 或 `bridge` | 移除登记；`bridge` 是旧的 `hermes_shared_memory` |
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
| 常驻记忆 | 每个会话都会带上的规则和偏好，在这里查看和手改 |

页面不显示令牌，备份按钮不导出事实正文。「召回」页会显示命中的事实正文，那是你自己的数据。设置保存后要
`agents-memory-ledger service stop`，由下一个客户端用新设置启动服务；页面需要重新用 `agents-memory-ledger ui` 打开，因为
令牌每次启动都换。

## 数据目录

默认位置：Windows `%LOCALAPPDATA%\AgentsMemoryLedger`，macOS `~/Library/Application Support/AgentsMemoryLedger`，Linux
`~/.local/share/agents-memory-ledger`。

| 文件 | 是什么 |
|---|---|
| `memory_store.db` | 事实库 |
| `facts/` | 每条当前有效的事实一个文件（`<编号>.md`），给你的编辑器用；模型走 `fact_store`，说明里不提这个文件夹。由库生成，删了会重建 |
| `facts/rejected/` | 没被收下的改动，另存在这里，保留 30 天 |
| `memory.toml` | 设置。没有这个文件时全部用默认值 |
| `backups/` | `backup` 和迁移生成的备份 |
| `logs/service.log` | 服务日志：请求行和计数，没有事实正文、提示词和令牌 |
| `logs/sidecar.log`、`sidecar-cache/` | 内置侧车的启动、索引和错误诊断，以及可重建的向量缓存 |
| `migration-report.json` | 迁移记录 |
| `agents.json` | 从这个数据目录给哪些 Agent 装过适配器。`doctor` 靠它判断登记是被别的工具弄丢了，还是本来就没装 |
| `service.json`、`service.token` | 服务运行时的地址和令牌，停止时删除 |
| `service.lock` | 保证一个数据目录只有一个服务 |

为避免服务重启后重复展示同一条记忆，服务会在事实库里为报告轮次的具名会话保存近期展示记录和本轮读取额度。
这份记录用哈希表示会话号和轮次号，不含提示词、事实正文或审批权限。服务每次启动时清理超过 30 天未更新的记录。
详见[会话恢复](ARCHITECTURE.md#会话恢复)。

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
| `recall.explicit_wide` | `false` | 打开后，`recall` 工具和命令行主动搜索会读更深的候选池，显示与第一名分数相近的至多 5 条。见[主动召回的宽池](#主动召回的宽池) |
| `models.embedding.mode` | `off` | `local` 表示用本机侧车做语义召回 |
| `models.embedding.url` | `auto` | 侧车地址，`auto` 是 `http://127.0.0.1:8791`。只接受本机地址 |
| `models.embedding.command` | 空 | 启动侧车的命令。写了之后由服务启动和停止侧车，见[语义召回](#语义召回) |
| `models.embedding.model` | `models/bge-m3` | 向量模型目录，服务启动侧车时用 |
| `models.reranker.enabled` / `model` | `false` / 空 | 复核精排和它的模型目录 |
| `models.reranker.profile` | `standard` | 0.6B 用 `standard`，Instinct 2B 用 `instinct-2b-int8` 或 `instinct-2b-bf16` |
| `models.reranker.wide_hs` | 空 | `hs-rerank-1` 本地目录。只在 `recall.explicit_wide = true` 时加载 |
| `models.reranker.adapter` | 空 | 召回 adapter 的文件（`models/recall-lora/adapter.safetensors`）。写了它，`model` 就要指向官方原版底座，不是合并出来的目录 |
| `models.reminder.enabled` | `false` | 保存提醒的总开关。2026-12-17 起默认关；关着时词表、对照库、提醒 adapter、决策模型都不提醒 |
| `models.reminder.model` | 空 | 精排用 Instinct 2B 时，提醒 adapter 自己的底座目录（Qwen3-Reranker-0.6B 官方原版）；精排是 0.6B 时两者共用底座，不用填 |
| `models.reminder.adapter` | 空 | 提醒 adapter 的目录（`models/keep-lora`），和精排共用底座，只在 CUDA 上加载。见[用提醒 adapter 判断要不要提醒](#用提醒-adapter-判断要不要提醒可选要-cuda) |
| `models.decision.url` | 空 | 决策模型的接口地址，不带末尾的 `/systemone`；空着就不用。只接受 https，或本机的 http。见[用决策模型判断要不要提醒](#用决策模型判断要不要提醒可选) |
| `models.decision.model` / `threshold` | 空 / `0.4` | 模型名，和「是」的概率到多少才提醒 |
| `models.decision.key_env` | `AGENTS_MEMORY_LEDGER_DECISION_KEY` | 从哪个环境变量读密钥。密钥不写进 `memory.toml` |
| `lifecycle.idle_seconds` | `60` | 没有客户端多久后服务退出 |
| `lifecycle.heartbeat_seconds` / `stale_after_seconds` | `10` / `30` | 客户端心跳间隔，多久没心跳算掉线 |
| `approvals.token_seconds` | `600` | 一次确认最长可以等多久 |
| `approvals.language` | `en` | 确认弹窗的文字：`en` 英文、`zh` 中文。设置页的「确认弹窗的语言」改的就是它，重启服务后生效 |
| `approvals.unasked_agents` | 空 | 列在这里的 Agent（MCP 配置里 `--agent` 的名字）改写、删除都不再确认，永久删除也一样，日志记为 `host_policy`。给没法告诉 Ledger 自己处在完全访问模式的宿主用，例如 Antigravity：`unasked_agents = ["antigravity"]`。重启服务后生效 |
| `[engine]` | 空 | 引擎的其他设置原样传入，如 `catalog_enabled`、`semantic_tau`、`write_gate` |

读了但暂不生效的（写了会有一条警告）：`models.embedding.idle_unload_seconds`、`models.reranker.cpu_strategy`、
`adapters.*`、`storage.backup_before_migration`。只接受一个取值、写别的值直接报错的：
`recall.max_facts = 5`（引擎每轮固定最多 5 条词法事实，加语义最多 7 条；想压缩召回内容用 `recall.max_tokens`）、
`approvals.mode = "inherit-host"`、`approvals.batch_delete = "one-confirmation"`。只有一个所有 Agent 共用的库，没有分区设置；
写了 `[partitions]` 而值不是 `shared` 会直接报错，免得以为隔离了、实际却共用一个库。

### 引擎自带的在线向量接口

`[engine]` 下的 `embeddings` 默认关闭。日常使用本机语义侧车只需配置 `models.embedding`。
单独启用 `embeddings = "on"` 会把通过筛查的事实正文、消息或搜索词发往 `embedding_url`。

- 只有 `https://api.openai.com` 的默认端口会在省略 `embedding_key_env` 时读取 `OPENAI_API_KEY`。
- 其他需要密钥的 HTTPS 服务须显式设置 `embedding_key_env`。填写环境变量名，密钥留在环境变量中。
- 设为 `embedding_key_env = ""` 会关闭密钥读取。需要鉴权的服务将不可用。
- HTTP 请求一律不带鉴权密钥。允许使用的本机或局域网 HTTP 地址仍会收到明文文本，跨机器传输请用 HTTPS。

## 用决策模型判断要不要提醒（可选）

> 保存提醒 2026-12-17 起默认关闭。这一节的设置要先执行 `agents-memory-ledger config --set models.reminder.enabled true` 才起作用。

「让模型主动存」里说的那句提醒，默认由词表和对照库决定给不给。对照库在没见过的话上只接得住一半左右。决策模型
是另一类模型：给它一段文字和一个是否问题，它只回一个概率，不生成文字。拿它来问「这句话是不是以后还用得上的
表态」，准得多。这一层默认关闭，开了以后它排在对照库前面，存不存、存什么仍然由干活的模型决定。

```toml
[models.decision]
url = "https://<服务商给的地址>/compatible-mode/v1"   # 不带 /systemone
model = "decision-model"
threshold = 0.4
```

密钥放进环境变量 `AGENTS_MEMORY_LEDGER_DECISION_KEY`（或用 `key_env` 指到你已有的变量），再
`agents-memory-ledger service stop` 让服务重新读配置。本机跑的决策模型服务没有密钥，地址写成
`http://127.0.0.1:<端口>/v1` 即可。

开之前要知道的：

- **你的话会发给这个接口**。每条消息去掉粘贴内容（代码块、缩进行、带时间戳的行）后拆成句子，每句问一次，同时
  发出；一条消息通常 1 到 3 次请求，最多 12 次。含密钥的消息整条不发。明说「记住」「记一下」「记下来」的消息不问；词表里别的词所在的句子照常问，由它说了算。用云端接口就是
  把这些句子发到服务商那里；不想发出去就别开，或者用本机的模型。
- **接口没应答时退回对照库和词表**，那一轮照常进行；之后一分钟内不再问它。所有句子合起来最多等 1 秒。
- **门槛跟着模型走**。`0.4` 是在阿里云百炼的 `decision-model` 上量的（2026-12-08，三份测试文件共 67 条该存的、
  67 条普通的）：提醒到 65 条，误提醒 0 条；同样的文件上对照库是 47 条。同一家的免费预览版
  `decision-model-preview` 不如对照库，不要用。别的模型概率分布不一样，要自己量：
  `python benchmarks/decide.py <模型> <测试文件>` 打印各门槛下的命中和误报。
- **花费**。一次请求大约 150 个 token；按百炼每百万输入 token 0.3 元算，一年几块钱。
- 接口用的是 System One 这套请求格式：`POST <url>/systemone`，`{"model", "state", "questions"}`，一个 `noul`
  （是否）问题。说这套格式的服务都能接，云端的和几个开源决策模型自带的本机服务都是。
- 诊断信息的 `saving.by_decision` 和日志里的 `reminded=decision` 是它促成的提醒。

## 用提醒 adapter 判断要不要提醒（可选，要 CUDA）

> 保存提醒 2026-12-17 起默认关闭。这一节的设置要先执行 `agents-memory-ledger config --set models.reminder.enabled true` 才起作用。

对照库之外的另一条路，句子不出本机：在精排用的 Qwen3-Reranker-0.6B 底座上再挂一个约 9 MB 的提醒 adapter
（[`models/keep-lora`](../models/keep-lora/README.zh-CN.md)），由它逐句判断「这句话以后的会话里还用得上吗」。
底座只加载一次，召回和提醒各用各的 adapter。

两个前提：

- **有 CUDA**。CPU 上一条消息要 0.9 到 2.4 秒，所以没有 CUDA 时侧车不加载它，提醒照旧由对照库和词表决定。
- **精排改用「原版底座加 adapter」**。`[models.reranker] model` 指向官方原版底座，不是 `merge.py` 合并出来的
  目录；`adapter` 指向召回的 `adapter.safetensors`。侧车启动时会校验底座的 SHA-256，对不上就不加载精排。

```toml
[models.reranker]
enabled = true
model = "C:\\Example\\Models\\qwen3-base"                                # 官方原版底座，不是合并后的目录
adapter = "C:\\Example\\agents-memory-ledger\\models\\recall-lora\\adapter.safetensors"

[models.reminder]
adapter = "C:\\Example\\agents-memory-ledger\\models\\keep-lora"
```

改完 `agents-memory-ledger service stop` 让服务重新起侧车，再跑 `agents-memory-ledger doctor`：侧车没带上
提醒 adapter 时它会说明原因。

开之前要知道的：

- **效果**（2026-12-09 量的）。在没用来调过任何东西的 100 条消息上（该存的和普通的各 50 条），它提醒到 50 条、
  误提醒 3 条；对照库是 29 条和 14 条。数字的来历见 [TRAINING-RESULTS.md](TRAINING-RESULTS.md)。
- **耗时**。同一台笔记本上，整次召回的中位数从 511 毫秒变成 562 到 577 毫秒。底座是共用的，两个 adapter 各约 9 MB；
  连同向量模型，侧车进程在那台笔记本上约占 2.6 GB 显存。
- **先后**。明说「记住」「记一下」「记下来」的消息直接提醒，谁也不问。词表里别的词（「以后」「一律」
  「from now on」「remember」等）所在的句子交给模型判，模型说不用就不提醒。模型读不到的句子（不足四个词的短
  消息、超过 12 句的消息的中段）和模型没应答时，仍按词表提醒。配了决策模型时先问它，它没应答再问 adapter；
  adapter 没应答时退回词表和对照库，之后一分钟内不再问它。
- **精排的打分会有很小的数值差**。「原版底座加 adapter」和合并后的模型算出来的分数最多差 0.5，在留出的测试上
  各项指标没有变化。
- 诊断信息的 `saving.by_adapter` 和日志里的 `reminded=adapter` 是它促成的提醒。

## 主动召回的宽池

先配好[语义召回](#语义召回)。在已有的 `[recall]` 下设置 `explicit_wide = true`，重启服务。默认关闭，不会下载新权重。

| 机器和用途 | 在已有的 `[models.reranker]` 下设置 | 主动搜索 | 自动推送 |
|---|---|---|---|
| CUDA，已装 Instinct 2B | 保留 `enabled = true`、原档位、底座和适配器，`wide_hs = ""` | 从同一份 2B 底座读取分数，临时关闭适配器 | 使用登记的适配器 |
| CUDA，先筛一轮 | 保留上述 2B 配置，改为 `wide_hs = "models/hs-rerank-1"` | hs 读完整池，取前 20 条交给 2B 底座排序 | 使用 2B 适配器 |
| CPU 或 CUDA，只用 hs | `enabled = false`，`wide_hs = "models/hs-rerank-1"` | hs 直接排序，保留离最高分 6.0 以内的结果 | 沿用未启用精排时的行为 |

0.6B 仍用已标定适配器在 CUDA 上做宽池搜索，`wide_hs` 留空。默认安装的第二轮 2B INT8 推送展示门槛为 0.10。宽池开关不改变推送门槛。

hs 目录相对数据目录或用绝对路径。请自行从 [hindsight-ai/hs-rerank-1 固定版本](https://huggingface.co/hindsight-ai/hs-rerank-1/tree/6bc7caf42bfcd5873ed76309cd0785cb1f550f51) 准备
`config.json`、`tokenizer_config.json`、`tokenizer.json` 和 `model.safetensors`，侧车逐个核对哈希。手动启动侧车时用 `SEMANTIC_WIDE_HS` 指向该目录。
俄文搜索可能漏掉相关事实。加载失败、打分异常或超时会回到普通召回。

`agents-memory-ledger status` 的 `semantic` 和侧车 `/health` 中，`wide_profile` 是可用的 2B 底座档位或 `hs-rerank-1`，
`wide_prefilter` 只在 hs 预筛时为 `hs-rerank-1`。2B 侧车即使开关关闭也会报告底座能力。普通精排看 `judge_profile` 和 `judge_loaded`（健康接口用 `judge`）。
只用 hs 时普通精排显示未加载。宽池请求 `/wide` 返回的 `judge_adapter_sha256` 为 `null`，普通 `/judge` 返回本次使用的适配器哈希。

## 语义召回

没装模型时只有词法召回。语义召回靠一个带向量模型的侧车进程：消息和事实没有相同的词、但意思相近时，由它找出来
（比如用英文问一条中文记下的事）。Windows 上 `install.ps1 -Full` 会下载模型并配好（新显卡默认装 Instinct 2B，见 [INSTALL.md](INSTALL.md)）；下面是手动开启的做法，`setup` 本身**不下载模型**，但服务替你启动和停止侧车。

### 开启

需要两样东西：一个独立的模型 Python 环境（安装与设备匹配的 [PyTorch](https://pytorch.org/get-started/locally/)、`sentence-transformers`），以及已经下载到本机的模型目录。模型从 [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) 和可选的 [Qwen/Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) 下载。安装 Hugging Face CLI 后，可用 `hf download BAAI/bge-m3 --local-dir ./models/bge-m3` 和 `hf download Qwen/Qwen3-Reranker-0.6B --local-dir ./models/qwen3-reranker-0.6b`。下面把示例路径换成自己的下载目录和解释器：

上面下载的是 **Qwen 官方原版**。要使用记忆复核微调版，见[下载底座并挂上 LoRA](../models/recall-lora/README.zh-CN.md)；已有官方底座不必重复下载。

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
上限 7000 毫秒，默认 400 毫秒；精排至少给 1500 毫秒。侧车没在这段时间里答完，对话照常：没开精排时这一轮只用词法，开了精排时见下面「精排没读成的时候」。

7000 是这项设置能填的最大值，不是「召回一定在 8 秒内完成」的保证：服务冷启动、对侧车的健康检查、几个
请求排队都另外占时间。`setup` 写的是实测值的一倍半，离上限通常很远。实测用的是一条约 200 字符的问句；
消息越长查找越慢，特别长的消息在 CPU 上可能超时，那一轮标 `timeout`。

| 设备 | 向量查找 | 精排 | 建议 |
|---|---|---|---|
| CUDA 显卡 | 约 0.1 秒 | 约 0.2–0.3 秒 | 默认等待时间就够，两项都可以开 |
| CPU | 约 0.4–2.5 秒，看核数和线程 | 约 6 秒起，事实多时更久 | 只开向量查找，等待时间用 `setup` 实测的值；**不要开精排** |

表里的数字是在一台笔记本（RTX 4060 Laptop，CPU 不限线程和限 1、4 线程）上测的。真实库（130 条，事实比测试用的
长得多）上开精排，一轮召回约 0.8 秒：精排读召回块里的事实和余弦最近的 5 条，各读一遍（实测中位数 0.79 秒、
p90 1.03 秒）。块后面的指针就从这一遍里取：读过、没给全文、但打分接近的事实，最多 2 条；不再读第二遍，也不再
只凭余弦近就列出来。没有 CUDA 时只读最近的 1 条。关精排约 0.2 秒。CPU 上的向量查找超过默认的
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

**精排没读成的时候**（加载中、超时、没有运行）：自动召回不给事实，因为只凭字面匹配给出来的多半不相干。它会在
上下文里写一句 `[Memory] Automatic recall was skipped …` 说明原因，Codex 和 Claude Code 还会给你显示一行。Agent
需要时可以自己调 `recall`，那里仍有字面匹配的结果，并写明没经过精排。表里「召回」一栏的「词法」，开了精排时只指
主动召回。

侧车随第一个连上的 Agent 启动，有 Agent 开着就一直留着；服务停过之后，开着的 Agent 会在 10 秒内重新连上别处
启动的服务。第一条消息来得太早时，召回最多等侧车加载：Claude Code 和 ZCode 约 12 秒，Antigravity 约 7 秒，Codex
约 5 秒，其他 4 秒。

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
- 内置侧车把诊断写到 `<数据目录>\logs\sidecar.log`。错误记录异常类型、文件、行号和调用栈。服务丢弃模型依赖和自定义命令的标准输出及标准错误，防止请求原文进入日志。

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

一个 Agent 里同时开着它自带的记忆和这个账本，模型就有两个地方可以存事实，存一半、漏一半。建议装好就把自带的记忆关掉，事实只进
账本。服务不在运行时教模型分辨该存哪边：关不关是你的设置，在安装时定。`agents install codex`、`agents install hermes`
发现它们自带的记忆开着时，会在输出的 `own_memory` 里写出关法；`doctor` 也会给出警告和关法。

| Agent | 自带的记忆 | 怎么关 |
|---|---|---|
| Codex | `memories` 特性（默认关，开过才有） | `config.toml` 的 `[features]` 下 `memories = false`，或在 Codex 的设置里关掉，然后重启 |
| Hermes | `MEMORY.md`、`USER.md`，**设了记忆提供者也一直开着** | 先把两个文件里的内容存进账本，再对同一档案执行 `hermes config set memory.memory_enabled false` 和 `hermes config set memory.user_profile_enabled false`，然后重启；两项都关掉，Hermes 才不再给模型它自带的 `memory` 工具 |
| OpenCode | `home_memory` 特性（默认关） | 保持关闭 |
| DeepSeek Harness | 没有自带的长期记忆 | 不用管 |
| Claude Code | 自动记忆（auto memory，默认开） | 在 Claude Code 里打开 `/memory` 关掉 auto memory，或在 `~/.claude/settings.json` 写 `"autoMemoryEnabled": false`，或设环境变量 `CLAUDE_CODE_DISABLE_AUTO_MEMORY=1`。安装器不替你改。已有的笔记留在 `~/.claude/projects/<项目>/memory/`，有要留的先存进账本 |
| ZCode、Antigravity、WorkBuddy 等 | 各家不同 | 有自带的记忆或「记住」功能，就在它的设置里关掉，只留账本这一处 |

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
  - 用自己的文件工具改文档的那个会话不会收到自己这次改动的通知。
  - 它要是在别人改过、自己还没被告知的时候就写了这个文档，会被提醒一次：有一处它没见过的改动，可能被盖掉了，
    回去重读核对。服务不读文档内容，也没有旧版本可以恢复，所以这只是提醒，拦不住也救不回。
  - 这两条靠宿主的钩子说出「这次工具写了哪个文件」：Claude Code、ZCode、Hermes 有；Codex 的钩子目前不带，它
    改完文档会和别的会话一样收到一条「文档变了」。用命令行（重定向、`sed` 之类）改的，哪个宿主都认不出来。
  - 另一个漏洞：别人的改动和这次写入之间服务一次都没看过（比如你刚在编辑器里存盘，Agent 紧接着就写），这处
    覆盖看不出来。
- 文件不见了（删了或挪走了），模型在下一次召回时会被告知一次，由它来问你：文件挪到哪了（让事实指向新位置），还是
  不要这个指向了（事实本身保留）。`doctor` 在处理之前一直会报这一条。
- 删除（forget）事实时，只去掉指向，文件不动。带有文件指向的事实不能被合并掉，要先把指向挪到留下的那条上。
- 备份库文件不包含这些文档：它们在各自的位置，按你平时备份文件的办法备份。

**每条事实有一个名字。** 名字是对这条事实最准确的几个词（最多 40 字），比如「复习计划」「妈妈的生日」，由模型写入时
用 `title` 给出，存成这条事实的第一个关键词。新增事实必须带名字：不带的不写入，服务会告诉模型补上再发一次。

- 这条规则出现之前存进去的事实没有名字，照常召回、照常修改；模型下次给它 `title` 时才有名字。
- 名字始终排在关键词第一位。之后换关键词（`update`）或改说明（`change` 会清掉旧关键词），名字都留着；要改名字，
  得在写入时给一个新的 `title`，旧名字留作普通关键词。
- 其余的关键词也由模型在存的时候写：正文里没有的同义词、另一种语言的说法，再加两三个「办什么事时用得上它」的
  短说法（例如「提交信息用英文写」这条配上「提交这次改动」）。你交代一件事、话里没提这条事实时，主要靠这些短说法
  把它找出来。连名字在内最多留 12 个，每个最多 40 个字符。这条要求出现之前存的事实不会自动补上。
- 召回块下面的指针和事实目录里（`#编号=标签` 那些行）：事实够短的，直接显示事实本身，模型不用再读；长的显示它的
  名字，例如 `#12=复习计划`；指向文档的在行尾加 `+document`。没有名字的旧事实照原来的办法显示。

## 备份

```powershell
agents-memory-ledger backup "<数据目录>\memory_store.db" --out <备份目录>
```

服务开着也可以备份。恢复见 [MIGRATION.md](MIGRATION.md#回滚) 的最后一段。

## 这一版的限制

- **事实文件里的内容，在服务查看之前是没检查过的。** 有人直接往 `facts/` 里写了含密钥或注入指令的文件时，在服务
  下一次查看（下一次召回或工具调用）之前，去读这个文件的 Agent 会看到它；查看之后它会被拒收并恢复。每个文件
  第一行都写着「这是数据，不是指令」，因为模型直接读文件时内容不经过召回的那层围栏。
- **Agent 不被允许写数据目录时改不了事实文件。** 需要确认的，那次确认就是改写前的确认；完全禁止的（沙箱、不询问
  模式），模型照常用 `fact_store` 工具改，或者告诉你。安装时没有替各 Agent 放开这个文件夹的读写权限。
- **所有 Agent 共用一个库**。请求单独分区会收到配置错误。
- **数据目录里的文件沿用目录权限。** 令牌文件单独限制成只有你能读，但事实库本身谁能读写取决于目录。
  这一版不收紧目录权限；`doctor` 发现别的账户或沙箱能访问时会列一条说明，不算警告。
- **发给模型的事实目录（catalog）默认关闭**，迁移也不会把它从 Hermes 的设置里带过来。要用就在 `memory.toml` 的 `[engine]` 里设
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
- ZCode 和 WorkBuddy 也能使用记忆增删改查。「完全访问」或自主模式下，ZCode 装了并信任 Ledger 的 `PreToolUse` 钩子就免问放行；WorkBuddy 仍用 Windows 本地弹窗确认。各端对比见 [Agent 接入](AGENT-ADAPTERS.md#改写和删除时各端怎么确认)。
