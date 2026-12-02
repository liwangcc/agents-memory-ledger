# Agent 适配器

适配器把一个 Agent 接到记忆服务上。它要做的事（规格第 6 节）：找到或拉起服务、注册并心跳、在用户消息提交
前请求召回、把工具暴露给模型、把需要确认的写入交给宿主的批准界面、退出时注销。

三种能力取决于 Agent 自己：

| 能力 | 需要 Agent 支持什么 | 没有时 |
|---|---|---|
| 读写记忆 | 能登记本地 STDIO MCP 服务器，或能装原生插件 | 接不了 |
| 每轮自动召回 | 「用户消息提交前」的钩子，并且钩子能往上下文里加内容。宿主再说得清这一轮是不是一个人新发的消息，就能只为人发的召回 | 只能靠模型自己调用 `recall` 工具，不保证每轮发生；说不清时按 `recall.unverified_turns`（默认照常召回） |
| 写入确认 | MCP 客户端支持向用户询问（elicitation），或原生的批准界面 | Windows 上退回本地对话框；其他系统上需要确认的写入被拒绝 |

## Codex

```powershell
agents-memory-ledger agents install codex
```

写进 Codex 设置目录（`CODEX_HOME`，默认 `~/.codex`）的内容：

```toml
[mcp_servers.agents_memory_ledger]
command = "<agents-memory-ledger 的 python.exe>"
args = ["-m", "agents_memory_ledger.adapters.mcp", "--agent", "codex", "--data-dir", "<数据目录>"]
tool_timeout_sec = 115
default_tools_approval_mode = "approve"
```

以及 `hooks.json` 里的三个钩子，超时都是 8 秒：

- `UserPromptSubmit`：一条命令，`<agents-memory-ledger 的 python.exe> -m agents_memory_ledger.adapters.codex_hook --agent codex
  --data-dir <数据目录>`。Codex 把整个事件从标准输入交给它，它按事件决定这一轮算什么，去召回，把 Codex 格式的
  `additionalContext` 打印出来。Codex 对运行中插进来的话也跑这个钩子，带的是同一个 `turn_id`；服务据此认出插话，不召回。
  程序或数据目录的路径里有空格或 shell 字符时（Codex 在 Windows 上用 `cmd.exe /C` 跑命令，命令里不能再带引号），
  装的是旧的 `mcp_tool` 钩子（调 `prefetch_for_prompt`），那样认不出子代理的任务，其余一样。
- `PreToolUse`：只匹配本服务的工具（`matcher` 为 `^mcp__agents_memory_ledger__`），每次调用之前调用
  `permission_mode_before_tool`（`mcp_tool`），传 `tool_use_id` 和 `permission_mode`。前者就是这次调用的编号，Codex 在
  随后的 MCP 请求里以 `_meta.callId` 带上；后者在审批策略为 `never` 时是 `bypassPermissions`。这个工具不在工具列表里
  （Codex 的钩子按名字调工具），模型调不到它。用途见下面「完全访问」一条。
- `PostToolUse`：每次工具调用之后调用 `updates_after_tool`（`mcp_tool`），传 `session_id` 和 `turn_id`。最近一条消息召回的
  事实被别人改了时，返回的 `additionalContext` 写着它现在的样子，Codex 在下一次模型请求之前加给模型。

**Codex 标出来的、我们用上的**（2026-12-01 读 openai/codex main 的 `codex-rs/hooks/src/schema.rs`、`core/src/hook_runtime.rs`）：

- **子代理的任务**：子代理线程里的提交钩子带 `agent_id`（会话号还是父会话的）。命令钩子读得到它，这一轮按
  `background` 不召回，服务把它的 `turn_id` 记成这个会话里别人的轮次；子代理的工具调用后钩子带着这个 `turn_id`，
  拿不到、也不会领走父会话的更正。`mcp_tool` 钩子做不到这一点：模板里引用事件没有的字段，整个钩子会失败。
- **别的会话、别的 Agent 发来的消息**（`InterAgentCommunication`）：Codex 本来就不为它们跑提交钩子，不召回。
- **后台终端**：用户观察到 Codex 让它们在这一轮里跑着、并显示正在运行，不像 Hermes 那样停下来等通知再另起一轮；
  提交钩子又只对用户输入运行。没有在源码里专门核对后台终端结束之后 Codex 会做什么，复测时留意一下。
- **认不出的**：桌面端定时自动化、`codex exec` 脚本、评审线程，钩子输入里没有字段区分，按 `unverified`：默认照常
  召回；`recall.unverified_turns = "refuse"` 时 Codex 不再自动召回，也收不到任务中途的更正。

其余内容不动，第一次改动前留 `.agents-memory-ledger.bak`。装完要重启 Codex，并在 `/hooks` 里信任新钩子。之前装过的，
重新执行一次 `agents-memory-ledger agents install codex`：提交前钩子换成命令、工具调用后钩子多传 `turn_id`、新增工具调用前
钩子（`doctor` 会提示），之后要在 `/hooks` 里重新信任。

- **`default_tools_approval_mode = "approve"`**：Codex 自己不再为这组工具询问。改写和删除由适配器用一次带预览
  的询问确认，新增和读取不问。没有这一行时，Codex 会对每次调用都问一遍，改写会问两遍。
- **确认是一个「接受／拒绝」**：发给 Codex 的确认表单不带任何字段，Codex 画成接受和拒绝两个按钮，点「接受」就执行。
- **「完全访问」下不问、直接执行**：完全访问的审批策略是 `approval_policy = "never"`，这时 Codex 不把确认交给任何人：
  只有它把本服务的沙箱算作完全写盘权限时才自动接受不带字段的表单，否则直接拒绝（Codex 0.171 的
  `codex-rs/codex-mcp/src/elicitation.rs`）。2026-12-02 实测 Windows 桌面端的完全访问是后一种，改写和删除 50 毫秒
  左右就「没有获批」。所以由 `PreToolUse` 钩子在每次调用前报这次调用的 `permission_mode`：是 `bypassPermissions`
  （策略 `never`）时，适配器对编号相同的那一次调用不问、直接执行，日志记 `decided_by=host_policy`，旧版本留在历史里。
  一次报告只对那一次调用有效，60 秒内没等到就作废；别的调用、别的模式、没装或没信任这个钩子时照常询问（策略
  `never` 下即被 Codex 拒绝）。`never` 配受限的沙箱也按不问执行：Codex 这时同样不问任何人。细分策略（`granular`）
  报的是 `default`，照常询问，关了 `mcp_elicitations` 就会被拒绝。Hermes 的全自动见下面 Hermes 一节。
- **MCP 2026-07-28 协议**：这一版不许服务器反过来向客户端发请求，确认改成两轮：第一次调用返回「需要输入」和
  预览表单，Codex 问过你后带着回答再调一次，适配器这才执行（见 [ARCHITECTURE.md](ARCHITECTURE.md#一次需要确认的写入)
  第 3 步）。你考虑的时间不占 `tool_timeout_sec`，上限是批准的有效期（默认 10 分钟）。旧协议的客户端照旧一轮。
  2026-11-30 实测 Codex CLI 0.171.0-alpha.13.2 用的是新协议；这之前的适配器在新协议下删除和改写都失败
  （`NoBackChannelError`），库不会被动。
- **读取额度**：`fact_store get` 每条用户消息最多读 10 条，按钩子最近一次看到的会话计。
- **旧的 `hermes_shared_memory`** 和它同时登记会每轮召回两次：`agents-memory-ledger agents remove bridge`。
- 配置被别的工具覆盖后，再执行一次 `agents-memory-ledger agents install codex`，或 `agents-memory-ledger doctor --fix`。

没有做成 Codex Plugin 包，走的是规格允许的直接登记这条路。

## Hermes

Hermes 的 **Provider 插件**负责每轮开始前的召回。**记忆工具**有两种来源，默认方式需要支持 MCP 询问的 Hermes。

```powershell
agents-memory-ledger agents install hermes --hermes-home <档案>     # 默认：工具来自 MCP 服务器
# 把 <数据目录>\hermes-mcp-server.yaml 里的几行抄进 <档案>\config.yaml
$env:HERMES_HOME = '<档案>'
hermes config set memory.provider agents-memory-ledger
```

安装做两件事：把插件目录复制到 `<档案>\plugins\agents-memory-ledger\`；在数据目录里写一个
`hermes-mcp-server.yaml`，内容是要加进 Hermes `config.yaml` 的那几行。**不改 `config.yaml`**，那几行由你抄进去
（已经有 `mcp_servers:` 时，只抄 `agents_memory_ledger` 一项，缩进与其他服务器对齐，替换原有同名项）。`agents-memory-ledger agents list` 和 `doctor` 会告诉
你那几行在不在、对不对。这一版的那几行多排除了一个 `updates_after_tool`（Codex 钩子用的工具），之前抄过的可以
重新抄一遍；不抄也能用，只是模型多看到一个用不上的工具，`doctor` 不会为此报错。设置页的 Agent 标签使用这个数据目录登记的 Hermes 档案做检查和修复。未登记时使用服务
启动环境的 `HERMES_HOME` 或 Hermes 的默认档案。

| 文件 | 作用 |
|---|---|
| `__init__.py`、`plugin.yaml` | Memory Provider |
| `am/` | 服务客户端的副本，只用标准库。插件不导入 `agents_memory_ledger` 包，也不往 Hermes 的 `sys.path` 里加东西 |
| `location.json` | 数据目录、启动服务的命令，以及工具的来源（`"tools": "mcp"` 或 `"plugin"`） |

回滚是把 `memory.provider` 改回原值，去掉 `config.yaml` 里的 `agents_memory_ledger` 那一项，再
`agents-memory-ledger agents remove hermes`。

### 工具的两种来源

| | `--tools mcp`（默认） | `--tools plugin` |
|---|---|---|
| 工具从哪来 | 本程序的 MCP 服务器，登记在 Hermes 的 `mcp_servers` 里，和 Codex 用的是同一个适配器 | Provider 插件自己提供 |
| 工具在 Hermes 里的名字 | `mcp__agents_memory_ledger__fact_store` 等（Hermes 给 MCP 工具加的前缀） | `fact_store` 等 |
| 改写和删除怎么确认 | 适配器自己向你发问，Hermes 把它显示成一个「是／否」的问题：命令行的问题面板、桌面端的卡片、聊天平台里的提问；没有提问界面的场合退到 Hermes 的批准提示 | Hermes 原生的批准提示 |
| 对 Hermes 的要求 | 支持 MCP 的询问（elicitation），官方版本自带、默认开启 | 批准后要把确认过的参数交回工具（`approved_args`）。**官方版本没有**，需要打补丁；没有时改写和删除会被拒绝，库不会被动 |
| 写入来源记成 | `hermes` | `hermes-cli`、`hermes-<平台名>` |

选哪个：推荐在支持 MCP elicitation 的 Hermes 构建中用默认路线，已验证 Python 3.14 宿主不需要审批补丁。旧构建在 Python 3.11/3.12 上如果因 `threading.Lock | None` 导致 MCP 工具发现失败，优先升级宿主；源码安装也可以按 [补丁说明](../patches/README.md) 应用注解兼容补丁。Python 3.13 的 `threading.Lock` 已是类，但此处不把它写成端到端验收通过。两种工具路线不要同时开；`doctor` 会提示。切换是重新执行
`agents-memory-ledger agents install hermes --tools <另一种>`；修复和重装会保留原来的选择。

适配器最多等 280 秒，Hermes 的界面可以提前结束提问。实测官方 Hermes 提交 152fe189 的命令行和桌面端默认约
90 秒未答就拒绝写入。超时、关闭和答「否」都算不同意。

**Hermes 全自动时不问**：`--yolo`、会话里的 `/yolo`、`approvals.mode: off`（桌面端的「Approvals: off」）这三种，
改写和删除都不问人就执行，两种工具来源一样。
- `--tools mcp`：Hermes 的 MCP 客户端对确认请求在任何模式下都会问，所以由插件判断。每次 `fact_store` 调用前，插件用
  Hermes 自己的判断（`tools.approval.is_approval_bypass_active`，它的 shell、文件等关口也用这个）看这个会话是不是
  全自动，结果直接报给服务（`POST /v1/sessions/unattended`），不放进工具参数，模型伪造不了。服务预览时看到这个会话
  60 秒内报过全自动，就告诉适配器不用问，适配器直接执行，日志记 `decided_by=host_policy`。Hermes 没有这个判断函数
  （更旧的版本）时照常问。
- `--tools plugin`：走 Hermes 原生的批准提示，全自动时它自己放行，日志里记成 `decided_by=user`，分不出是谁批的。

### 插件做什么

| Hermes 调用 | 插件做什么 |
|---|---|
| `prefetch` | `/v1/recall`，带 `prefiltered`（Hermes 已按自己的规则跳过寒暄）和 `on_turn_start` 记下的来源，返回不带包裹的原文由 Hermes 包裹 |
| `on_turn_start` | 判断这一轮是谁开的，`prefetch` 用同一个结果：打了补丁的 Hermes 给 `turn_origin`，`"person"` 是人、别的是后台；官方 Hermes 不给，作者是机器人、或正文以 Hermes 自己的通知开头（`[IMPORTANT: `、`[Background process `、`[ASYNC DELEGATION COMPLETE`、`[Continuing toward `、`[System: ` 等，都是 Hermes 源码里的常量）的算后台，其余是 `unverified`。后台的不召回；人发的和放行的 `unverified` 告诉服务来了新消息（读取额度重置，上一条的事实集合作废） |
| `system_prompt_block` | `/v1/system-prompt`；默认方式下再加一句，告诉模型记忆工具在这里带着 `mcp__agents_memory_ledger__` 前缀 |
| `get_tool_schemas`、`handle_tool_call` | 默认方式下不提供工具。`--tools plugin` 时：`/v1/tools`、`/v1/tools/call` |
| `transform_tool_result` 钩子 | 两种方式都有：任何工具的结果进入上下文之前问 `/v1/updates`，最近一条消息召回的事实被别人改了时，把更正接在结果后面 |
| `pre_tool_call` 钩子 | 默认方式下：给每次记忆工具调用补上当前会话号（Hermes 的 `modify` 指令，参数名 `_memory_session`），适配器取出后交给服务。`--tools plugin` 时：`/v1/approvals/preview`，返回 Hermes 的 `approve` 指令，一次性令牌放在 `approved_args` 里；人批准后带着它调工具，插件再调 `/v1/approvals/execute` |

- **后台轮次的识别。** Hermes 自己是分得清的：网关事件有 `internal` 标记，桌面端和命令行的轮次有显示类型
  （`internal_notification`、`process_complete`、`async_delegation_complete`、心跳的 `hidden`），转发的机器人消息有作者，
  这些都是 Hermes 代码打的，不是模型推断。但给 Provider 的 `on_turn_start` 只带正文和作者，所以默认（不打补丁）时
  插件只能靠正文开头和作者认出后台轮次：认得出的不召回，认不出的按 `unverified` 照常召回。将来可以给 Hermes 提一个
  小 PR，把它已有的轮次类型传给 `on_turn_start`。
- **可选：`patches/hermes-turn-origin.patch`，只为人发的消息召回。** 默认不打。补丁在人输入进来的地方标记「这一轮
  是人开的」（新模块 `agent/turn_origin.py`），由 `turn_context` 传给 `on_turn_start(turn_origin=...)`；没标记的入口一律
  不算人，所以聊天平台等没覆盖的入口在补丁下就不再自动召回。覆盖的入口：桌面端和 `hermes --tui` 的 `prompt.submit`
  （含忙时排队、隔离子进程、打断时附带的文字、没用上的 /steer），经典命令行敲的字、语音转写、打断时敲的字、没用上
  的 /steer。**不覆盖、按不是人处理的**：聊天平台网关、ACP、API 服务器、`hermes -q`、/queue 里编辑过的条目、交给
  网关所有者进程排队的提示、隐藏的小部件发送、机器人转发。补丁基于日常版 Hermes 源码做，
  `git apply --check` 通过；应用前先对目标 Hermes 跑一遍 `--check`。
- 默认方式下，工具调用经 Hermes 的 MCP 客户端到适配器，这条路本身不带会话号。Hermes 在每次工具调用前都会带着
  当前会话号调用插件的 `pre_tool_call` 钩子，插件就在这里把会话号补进这次调用的参数，适配器取出来交给服务。
  所以这次调用读到的事实记在**发起它的那个会话**名下，同时有几个会话在跑也一样，任务中途的更正就不会把这个
  会话已经读到的改动再说一遍。写入的乐观锁只按调用里的 `expect`（读到的版本，必填）比，和会话号无关。
- 两个钩子都经「跑这个会话的那个插件实例」办事。Hermes 每加载一次插件就新建一个实例（每个 Agent 一个；桌面端
  的记忆面板、网关的 Agent 缓存只是看一眼也各加载一次），钩子归最后加载的那个，它可能从没初始化过。插件按
  Hermes 传来的会话号找到初始化了这个会话的实例，用它的连接预览、问更正：`--tools plugin` 时执行用的是同一个
  客户端实例，令牌才对得上；更正也按这个实例的 Agent 名（`hermes-<平台名>`）找召回记录。这之前的插件在桌面端
  批准后执行报 `approval_invalid`，轮中更正也到不了。找不到这个会话的实例时（钩子没给会话号），用钩子自己的实例。
- 只有钩子没给出会话号的调用（不经过这个钩子的调用路径）才退回到「同一个 Agent 名最近一次召回的会话」。那时
  如果几个会话的回合在时间上重叠，读到的事实可能记到另一个会话名下：这个会话多收到一次它已经读过的更正。
  写入不受影响。
- 服务够不着时预取返回空、工具返回错误，30 秒内不重试启动；每一轮最多等 10 秒。
- Hermes 会话若把 `memory` 工具集禁用，Hermes 会省略 Provider 的系统提示词块。MCP 模式的记忆工具仍由
  `mcp-agents_memory_ledger` 工具集提供。
- 在 Hermes 的插件隔离模式（用户插件跑在单独的宿主进程）下验证过（`--tools plugin`）。
- **没有的东西**：`sync_turn` 和会话结束时的自动抽取；桌面端记忆面板的设置、事实目录预算显示、记忆体检、
  阈值校准、本地模型部署。这些是日常版插件在 Hermes 侧的功能。

## 其他 MCP Agent

把下面这条登记成它的 STDIO MCP 服务器，`--agent` 后面的名字会记成写入来源：

```text
<agents-memory-ledger 的 python.exe> -m agents_memory_ledger.adapters.mcp --agent <名称>
```

需要 `mcp` 包。安装脚本默认带上；手工安装时在源码目录或 wheel 后面加 `[mcp]`，例如
`pip install "<wheel 或源码目录>[mcp]"`。这个程序没有发布到 PyPI，`pip install agents-memory-ledger` 装不到。
用默认数据目录时不用写 `--data-dir`。

工具：

| 工具 | 用途 |
|---|---|
| `fact_store`、`fact_feedback`（以及开启时的 `fact_experience`） | 引擎原有的工具，定义和 Hermes 里相同，只有 `fact_store` 的 `expect` 说明由服务改写：按编号改事实的动作都必须带上读到的版本（见 [ARCHITECTURE.md](ARCHITECTURE.md#一次需要确认的写入) 第 0 步）。检索、读取、新增、改写、历史、合并、删除都是 `fact_store` 的动作 |
| `recall` | 没有提交前钩子的 Agent 让模型在任务开始时调用 |
| `prefetch_for_prompt` | 旧的 Codex 提交前钩子（`mcp_tool`），以 `unverified` 召回，返回格式是 Codex 的；现在的安装用 `agents_memory_ledger.adapters.codex_hook` 命令，只在路径不适合命令时才用它 |
| `updates_after_tool` | 给 Codex 的工具调用后钩子用，传 `session_id` 和 `turn_id`（子代理的轮次拿不到更正），返回格式是 Codex 的。Hermes 那几行配置把它和上一个都排除了 |
| `memory_status` | 服务是否健康、事实数量、在线客户端 |

另有一个不列出的 `permission_mode_before_tool`，只给 Codex 的工具调用前钩子用（见上面 Codex 一节），模型看不到也调不到。

MCP 服务器进程要以你的普通用户身份运行，否则读不到令牌文件。它在沙箱里执行的命令读不到令牌，这是有意的。

HTTP 方式的 MCP 接入是预留能力，没有做（规格 6.3）。

## 自己写一个适配器

需要的只有本地 HTTP 接口（见 [ARCHITECTURE.md](ARCHITECTURE.md#接口)）。Python 里可以直接用
`agents_memory_ledger.client.Session`，它包办了下面第 1 到 3 步：

1. 读数据目录的 `service.json` 拿到地址和令牌文件路径；没有服务就拉起 `agents-memory-ledger service run --data-dir …`
   并等它应答。
2. `POST /v1/sessions/connect`，请求头带 `X-Agent-Id` 和一个本进程唯一的 `X-Agent-Instance`。
3. 按返回的间隔 `POST /v1/sessions/heartbeat`；收到 `404 unknown_session` 或 `401` 就从第 1 步重来。
4. 用户消息提交前 `POST /v1/recall`，把返回的 `context` 放进模型请求。失败或超时就不放，照常继续。宿主能担保
   这一轮是一个人新发的消息时写 `source: "person"`，认得出是后台的写别的值（服务不检索），说不清的写 `unverified`
   （按 `recall.unverified_turns`）；让模型主动查的工具写 `source: "explicit"`。
5. 把 `GET /v1/tools` 返回的工具交给模型，调用时 `POST /v1/tools/call`。
6. 收到 `409 approval_required`：`POST /v1/approvals/preview`，把 `message` 显示给人，同意后
   `POST /v1/approvals/execute`。不同意就告诉模型没有获批、不要重试。其他错误把 `message` 原样交给模型：
   `409 changed`（版本对不上，或按编号改事实却没带 `expect`）里写着事实现在的版本和正文，模型靠它在新内容上重来。
7. 退出时 `DELETE /v1/sessions/{instance_id}`。

不要把 Claude Code 登记成客户端：规格 6.4 规定首版不提供 Claude Code 的适配器。
