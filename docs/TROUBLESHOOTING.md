# 排查问题

先跑这一条。它检查设置、事实库和全文索引、服务、两端的登记、语义侧车、数据目录权限。需要你动手的发现带
一条命令或做法；纯说明的（端口换了、某个客户端快要掉线）没有：

```powershell
agents-memory-ledger doctor          # 看问题
agents-memory-ledger doctor --fix    # 自动做能安全自动做的：重新登记适配器、重建全文索引
```

`doctor` 的退出码：0 没有错误（可以有警告），4 有错误。设置页的「诊断」页签是同一份结果。

语义侧车就绪时，`doctor` 会先让它把还没索引的事实索引上，再实测三次查找（开了精排再测一次精排），并把
实测值说出来（`models.speed`，没问题时是一条说明）。所以这时它要多花几秒，CPU 上开着精排可能十几秒。
10 秒是**每个**探测请求的上限，不是总时限：索引没建完或侧车不应答时，几个探测都等满，一次 `doctor` 可以
用掉半分钟以上。设置页的「模型」和「诊断」页签打开时跑的是同一套。

## 按现象查

| 现象 | 多半是 | 怎么办 |
|---|---|---|
| Agent 里完全没有召回 | 适配器没登记，或 Codex 的钩子没被信任 | `agents-memory-ledger agents list`；Codex 里到 `/hooks` 信任 `agents_memory_ledger` 的钩子；重启 Agent |
| 只有第一条消息没有召回 | 服务冷启动赶不上钩子的 8 秒 | 正常。Agent 开着时服务不会退出，之后不受影响 |
| 每轮召回两份 | 旧的 `hermes_shared_memory` 还登记着 | `agents-memory-ledger agents remove bridge` |
| Hermes 里没有记忆工具或工具读到另一个库（`doctor` 的 `hermes.tools`） | Hermes 的 `config.yaml` 里缺少 MCP 服务器，或登记与本次安装不一致 | 把 `<数据目录>\hermes-mcp-server.yaml` 里的内容抄进去。已有 `mcp_servers` 时只抄 `agents_memory_ledger` 一项，与其他服务器对齐并替换同名项。重启 Hermes |
| Hermes 里模型看到两套记忆工具（`doctor` 的 `hermes.tools`） | 插件在提供工具，`config.yaml` 里又登记了 MCP 服务器 | 去掉 `mcp_servers` 里的 `agents_memory_ledger`，或 `agents-memory-ledger agents install hermes --tools mcp`；然后重启 Hermes |
| `doctor` 报 `adapter.mcp`；Codex 或 Hermes 里没有记忆工具 | 安装本程序的那个 Python 里没有 `mcp` 包，MCP 适配器起不来 | 按 `doctor` 给的命令装上，重启 Agent |
| Hermes 里改写和删除总被拒绝，新增和读取正常 | 装的是 `--tools plugin`，而这个 Hermes 批准后不把确认过的参数交回工具（官方版本就是这样） | `agents-memory-ledger agents install hermes --tools mcp`，并把那几行抄进 `config.yaml` |
| 换了模型供应商之后记忆工具没了 | 切换工具覆盖了 Codex 的设置 | `agents-memory-ledger agents install codex`，或 `doctor --fix`；然后重启 Codex |
| 修复登记之后工具回来了，但还是不自动召回 | 整份 Codex 设置被覆盖时，钩子的信任也丢了 | 在 Codex 的 `/hooks` 里重新信任 `agents_memory_ledger` 的钩子，再重启 |
| Codex 对每次记忆工具调用都问，改写问两遍 | 登记里少了 `default_tools_approval_mode = "approve"` | `agents-memory-ledger agents install codex` |
| 改写和删除总是「没有获批」，但没见到询问 | Codex 的审批策略是 `never`（如完全访问），而工具调用前钩子没装或没被信任，Codex 拒绝了询问；或细分策略关了 `mcp_elicitations` | `agents-memory-ledger agents install codex`，在 `/hooks` 里信任 `PreToolUse` 钩子后重启 Codex；用细分策略的，打开 `mcp_elicitations` |
| DeepSeek Harness 里没有记忆工具，也不召回 | 插件装了，但没有哪个 `cordis.patch.yml` 挂上它和 MCP 服务器 | `agents-memory-ledger agents list` 看 `dsh` 的 `patch`；把数据目录里 `dsh-cordis-patch.yml` 的几行粘进 `<dsh 主目录>\cordis.patch.yml`，重启 dsh |
| OpenCode 里没有记忆工具，也不召回 | 插件没装、没加载，或者 OpenCode 是 1.x（插件接口不兼容） | `agents-memory-ledger agents install opencode`，再 `opencode service restart`；`opencode plugin list` 里应有 `agents-memory-ledger` |
| 工具返回 `approval_invalid` | 确认等得太久（默认 10 分钟），或令牌已经用过 | 让模型重新发起；要更久就调大 `approvals.token_seconds` |
| 工具返回 `changed`，**没有**弹过确认 | 这个会话读过这条事实之后，别处（比如另一个 Agent）改了它。提交时就被拒绝，什么都没写 | 正常的乐观锁行为。模型会被告知重新读这条事实，在现在的内容上重新发起。服务不会自动合并两边的改动 |
| 工具返回 `changed`，确认框**已经弹过**、你也点了同意 | 从弹出确认到执行之间，这条事实又被别处改了。你同意的那份改动没有写入 | 同上：让模型重读后重新发起，你会再看到一次确认 |
| `doctor` 说侧车在实测期间不再以这个库的侧车应答 | 侧车正好重启了，或者那个地址被别的库的侧车占了 | 再跑一次 `doctor`。这种情况不算测到了「太慢」，不会建议关掉语义召回或精排 |
| `doctor` 说实测时连接中途断了，或侧车答了错误，没有实测 | 侧车在那一刻重启、退出或出错 | 再跑一次 `doctor`，并看 `<数据目录>\logs\sidecar.log`。这不算「太慢」：只有请求发到了这个库的侧车、等满 10 秒没答，才会建议关掉 |
| `doctor` 说侧车没有及时说明自己索引的是哪个库，没有实测 | 侧车正忙，或者刚好不在了。这和「换成了别的库的侧车」是两回事 | 再跑一次 `doctor`。不改任何设置 |
| 状态是 `incompatible`，`doctor` 说侧车答完健康检查就断开连接 | 地址上的侧车每次响应后都会关闭连接，例如较早版本的独立脚本 | 为本服务选择空闲端口，或停止占用地址的旧侧车。配置里的命令用 `{server}`（安装目录里的 `agents_memory_ledger/sidecar_server.py`），再执行 `agents-memory-ledger service stop`。此状态下召回只用词法 |
| 命令行或适配器报「服务没有应答」 | 进程在沙箱里，或用另一个账户运行，读不到令牌 | 用你的普通用户身份运行。服务由谁启动，令牌就只归谁读 |
| 召回结果或 `status` 里语义显示「降级」 | 看 `degraded_reason` 和 `semantic.state`，含义见[使用说明](USER-GUIDE.md#状态) | `doctor` 对每一种都给做法，下面几行是常见的 |
| `doctor` 警告「侧车正在加载模型」 | 服务刚启动，侧车还没加载完（CPU 上二三十秒，第一次更久） | 等。这是警告不是错误，退出码 0。几分钟还不好看 `<数据目录>\logs\sidecar.log` |
| `doctor` 说「一次语义查找要 N 毫秒，召回只等 M 毫秒」（`models.speed`） | 这台机器上侧车答得比召回肯等的慢，每一轮都超时退回词法。CPU 上常见 | 照它给的命令执行：`agents-memory-ledger config --set recall.semantic_timeout_ms <值>`，再 `agents-memory-ledger service stop` |
| `doctor` 说精排太慢、建议关掉 | 精排加向量查找超过 Agent 等召回的 8 秒。CPU 上就是这样 | `agents-memory-ledger config --set models.reranker.enabled false`，再 `agents-memory-ledger service stop` |
| `doctor` 说侧车还在索引、还差 N 条（`models.index`） | 库刚迁移过来或刚写入很多事实，10 秒内没索引完 | 等一分钟再跑 `doctor`。期间没索引到的事实只能靠词法召回，查找偏慢，这一次没有实测，也不会建议改任何设置 |
| `doctor` 说侧车没有说明索引是否完整（`models.index`） | 侧车正忙（多半在建索引），或者那个地址上已经不是这个库的侧车 | 同上，等一分钟再跑。没得到回答不会被当成「索引完了」 |
| `doctor` 说一次查找没有得到回答、没有实测（`models.speed`） | 索引是完整的，但侧车 10 秒内没答一次查找：卡住了，或者机器当时很忙 | 看 `<数据目录>\logs\sidecar.log`，再跑一次 `doctor`。没得到回答不会被当成「太慢」，不会建议关掉语义召回 |
| `doctor` 说侧车刚才没应答、而服务刚才还看到它在服务 | 侧车正好在重启或退出 | 再跑一次 `doctor`。这种时候它不会向那个地址发任何查找或索引请求 |
| `setup --semantic-python …` 退出码 4 | 侧车没有在服务，或还没法实测。输出的 `models.sidecar.problem` 写着是哪种 | 侧车没起来看 `<数据目录>\logs\sidecar.log`（多半是那个 Python 里没有 `torch`）；还在索引就过一会儿跑 `doctor`，照它给的命令设等待时间 |
| `setup` 带了 `--reranker-model`，精排却是关的 | 实测太慢（CPU 上就是这样），或者空库里没有事实可读、测不了 | 输出的 `models.sidecar.said` 写着原因。库里有事实之后重跑同一条 `setup`；或 `agents-memory-ledger config --set models.reranker.enabled true`，`agents-memory-ledger service stop`，再跑 `doctor` 看实测 |
| 上下文里出现 `[Memory] Automatic recall was skipped …` | 精排这一轮没读成，括号里是原因：模型还在加载、超时、刚出过错，或没有在运行 | 前三种过一会儿自己恢复。一直出现就跑 `agents-memory-ledger doctor`，并看 `<数据目录>\logs\sidecar.log` |
| 召回的降级原因是 `invalid_answer` | 侧车的精排应答用不了，多半是侧车版本和程序不配套 | 看 `<数据目录>\logs\sidecar.log`；用本程序自带的侧车脚本（配置里的 `{server}`） |
| `doctor` 说侧车没有在服务（`failed`） | 侧车进程退出了：那个 Python 里没有 `torch` 或 `sentence-transformers`，或模型目录不对 | 看 `<数据目录>\logs\sidecar.log` 的最后几行，改好后 `agents-memory-ledger service stop` |
| 语义召回开着，但没有侧车 | `memory.toml` 里没写 `[models.embedding] command`，也没有手工启动 | `agents-memory-ledger setup --semantic-python <Python> --embedding-model <模型目录>` |
| `doctor` 说侧车索引的是另一个库（`foreign`） | 地址上是日常版的侧车（默认都是 8791）。召回不会用它 | `agents-memory-ledger config --set models.embedding.url http://127.0.0.1:8793`，再 `agents-memory-ledger service stop`；或先停掉日常版的侧车 |
| 检索漏掉明明存在的事实 | 全文索引和事实不一致 | `agents-memory-ledger doctor --fix` |
| `doctor` 说事实库损坏或读不了 | 库文件坏了 | `agents-memory-ledger service stop`，然后 `agents-memory-ledger restore <备份> <库文件>`。坏到 SQLite 打不开的文件会先被改名保留（`<库文件>.damaged-<时间>`），不会删除 |
| `doctor` 说精排模型目录不存在 | `[models.reranker] model` 指错了 | 改 `memory.toml` 里的路径，或 `agents-memory-ledger config --set models.reranker.enabled false`（设置页的「设置」页签也能改） |
| 配置报 `recall.max_facts ... is not supported` | 每轮召回的条数是引擎固定的（词法 5 条，加语义最多 7 条），不是设置 | 删掉这一行；想压缩召回内容用 `recall.max_tokens` |
| `/v1/recall` 返回 400，说 `max_facts` 或 `max_tokens` 不能按请求设置 | 这两个参数这一版不支持，不再默默忽略 | 请求里去掉它们 |
| `memory.toml` 改了没生效 | 设置在服务启动时读取 | `agents-memory-ledger service stop`，下一个客户端会重新拉起 |
| 服务起不来 | 设置有错，或令牌文件权限设不上 | `agents-memory-ledger service run` 在前台运行，错误会直接打印 |
| 端口不是 8797 | 8797 被别的程序占了 | 不用管，客户端从 `service.json` 读端口 |
| Hermes 桌面端的记忆面板是空的 | 那些是日常版插件的功能 | 用 `agents-memory-ledger ui` |
| `doctor` 里有一条「另有账户能打开数据目录」 | 目录权限允许别的账户或沙箱进来 | 这是说明，不是问题，见下 |
| 模型开始想直接改库文件 | 记忆工具的写入一直失败 | 先用 `doctor` 和 `agents-memory-ledger logs` 找出写入为什么失败 |

## 数据目录权限的说明

令牌文件单独限制成只有你、SYSTEM 和管理员能读。事实库和 `service.json` 沿用所在目录的权限，如果目录还允许
别的账户或沙箱访问（比如 Codex 的 Windows 沙箱账户），它们可以不经过服务直接打开事实库。

这一版接受这个现状，不收紧目录权限：日常版也是这样，Agent 有工具就会用工具。`doctor` 把它列成
一条说明，不计入警告。真正保证的是并发写入不互相覆盖：两个 Agent 同时改同一条事实时只有一个成功，另一个
被告知事实已变，旧文本留在历史里。

需要留意的只有一种情况：工具写入长期失败、你又坚持让模型写，这时它才可能绕开工具去改文件。所以写入报错
要及时处理。查看当前权限：

```powershell
icacls "<数据目录>"
```

## 看日志

```powershell
agents-memory-ledger logs -n 100
```

日志在 `<数据目录>\logs\service.log`，每个请求一行（方法、路径、状态、错误码、Agent、耗时），召回另有一行
（召回编号、条数、降级原因）；侧车状态每次变化也记一行（`semantic state=...`）。日志里没有事实正文、提示词和令牌，可以直接贴给别人看。

设置页「诊断」里的「复制诊断报告」给出版本、生效配置、在线客户端和各表行数，同样不含正文和令牌。

## 服务被强杀之后

数据目录里会留下旧的 `service.json` 和 `service.token`，不用清理：下一个客户端发现它不应答会重新拉起服务，
已经提交的事实都在。

## 彻底重来

```powershell
agents-memory-ledger service stop
agents-memory-ledger agents remove codex
agents-memory-ledger agents remove hermes
```

然后删除数据目录（**事实库也在里面**，先备份），重新 `agents-memory-ledger setup`。
