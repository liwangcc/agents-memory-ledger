# Agent 适配器

适配器把一个 Agent 接到记忆服务上。它要做的事：找到或拉起服务、注册并心跳、在用户消息提交
前请求召回、把工具暴露给模型、把需要确认的写入交给宿主的批准界面、退出时注销。

`agents-memory-ledger agents install` 不写名字时，给本机找到的 Codex、Hermes、OpenCode、DeepSeek Harness、ZCode、Claude Code 都装上（看
各自的设置目录在不在，ZCode 看 `.zcode`；`setup` 也这样做）；每个 Agent 剩下要人做的事在输出的 `next` 里。下面各节是点名安装时
每个 Agent 写了什么。ZCode 默认用用户级的 `~/.zcode/cli/config.json`，装过别的位置（比如测试工作区）时沿用记下的那个，
要换位置就点名并给 `--zcode-config`。

三种能力取决于 Agent 自己：

| 能力 | 需要 Agent 支持什么 | 没有时 |
|---|---|---|
| 读写记忆 | 能登记本地 STDIO MCP 服务器，或能装原生插件 | 接不了 |
| 每轮自动召回 | 「用户消息提交前」的钩子，并且钩子能往上下文里加内容。宿主再说得清这一轮是不是一个人新发的消息，就能只为人发的召回 | 只能靠模型自己调用 `recall` 工具，不保证每轮发生；说不清时按 `recall.unverified_turns`（默认照常召回） |
| 写入确认 | MCP 客户端支持向用户询问（elicitation），或原生的批准界面 | Windows 上退回本地对话框；其他系统上留给用户在终端里用 `agents-memory-ledger approve` 确认 |

各端的表单、提示歧义及完全访问行为见下表。这些是审批体验差异，不是记忆增删改查的可用性差异。

### 改写和删除时各端怎么确认

各项以已验证的 Windows 接入为准；即使允许免问，写入仍受 Ledger 的版本校验约束。

| Agent | 确认表单／界面 | 表单是否有歧义 | 完全访问／全自动是否免问放行 |
|---|---|---|---|
| [Hermes](#hermes)（默认 MCP） | 客户端「是／否」问题 | **无歧义**。选「是」并提交才执行 | **是**，加载 Ledger 插件并开启 Hermes 全自动模式即可。 |
| [Codex](#codex) | 客户端「接受／拒绝」按钮 | **无歧义**。点「接受」即批准这一次 | **是**，完全访问模式下，安装并信任 Ledger 的 `PreToolUse` 钩子即可。 |
| [Claude Code 2.1.322](#claude-code) | Claude 决定是否放行工具调用 | 需要 Ledger 手动确认时，勾选 `Approve` 后提交 | **是**，需启用 Ledger 的 `PreToolUse` 钩子。Auto 放行本次调用后，Ledger 直接执行。 |
| [ZCode](#zcode) | 普通模式下，宿主的工具授权和 Ledger 的写入确认是两步 | 宿主提供「允许一次」等明确选项；Ledger 写入表单需选 Yes 并提交 | **是**，在自主模式或完全访问模式下，安装并信任 Ledger 的 `PreToolUse` 钩子即可。 |
| [OpenCode 2.4.3](#opencode)（终端） | 客户端原生权限提示 | **选项明确，但预览不足**。终端只显示工具名，不显示改了什么 | **是**，加载 Ledger 插件并开启自动批准（如 `--auto`）即可。显式拒绝规则仍生效。 |
| [DeepSeek Harness 0.2.2-rc.5](#deepseek-harnessdsh)（Web） | 客户端原生审批卡片，显示改动预览 | **无歧义**。「拒绝」或「允许一次」 | **是**，加载 Ledger 插件并开启完全权限模式即可。 |
| [Antigravity](#antigravity) | Ledger 的 Windows 本地对话框 | **无歧义**，但要离开客户端处理 | **否**：它不报告权限模式。要免问只能在 `memory.toml` 写 `approvals.unasked_agents`，连永久删除也一并放行。 |
| [WorkBuddy](#workbuddy) 5.11.3（桌面） | Ledger 的 Windows 本地弹窗，不是客户端内的审批 | **无歧义**，但要离开客户端处理 | **否**，完全访问下仍弹同一个确认框。 |

**OpenCode 桌面兼容通过（2.4.3 本地后端源码核对，未实测桌面 UI）**：桌面与终端共用已有 Ledger 插件和审批后端，无需另写桌面钩子。桌面代码会显示改动预览；在桌面开启自动批准时，仍会按同一套权限规则放行。

## 哪些文字参与召回和保存提醒

适配器先按宿主提供的消息角色和来源选择用户发言。服务再去掉能识别的系统区块、环境信息、引用的回复和记忆钩子注入内容。
例如，Antigravity 的结构化消息只取 `<USER_REQUEST>` 内的文字。清理后只剩系统内容时，服务跳过这次查询。
没有角色或边界标记的纯文本无法可靠区分来源，宿主应直接传本轮用户发言。

清理后超过 500 个字符的消息，查询取开头 248 个字符和末尾 249 个字符，中间用单独一行省略号隔开。
保存提醒还会先排除代码围栏和日志，再按同样的上限截取。只出现在被省略部分的要求可能漏掉。
原消息仍用于完整的敏感信息检查。常驻记忆按会话单独提供，不参与查询。

## 钩子速查

**钩子是客户端在指定时机自动执行的动作。** MCP 工具让模型可以主动查账本；钩子让客户端在你发消息、模型用工具时自动做事。能手动查到记忆，不代表自动召回也装好了。

| 配置或报错里的名字 | 哪些客户端用 | 什么时候做什么 | 缺了会怎样 |
|---|---|---|---|
| `UserPromptSubmit` | Codex、ZCode、Claude Code | **回答前找记忆。** 你发来新消息时，Ledger 查找相关事实，再把命中的内容交给模型。本地查找不消耗对话模型的 token；交给模型的内容计入输入 token。[RTX 4060 笔记本实测](USER-GUIDE.md)召回中位数为 0.79 秒。 | 模型回答前不会通过这个钩子收到记忆。已配置的 MCP 工具仍可主动查。 |
| `PreToolUse` | Codex、ZCode、Claude Code | 调用 Ledger 工具**之前**，把本次调用的审批模式告诉 Ledger。它不负责召回，也不是一律批准写入。 | Ledger 收不到这次调用的免问信号。需要确认的改写或删除仍走确认流程；如果 Codex 禁止询问，写入可能被拒。 |
| `PostToolUse` | Codex、ZCode、Claude Code；Antigravity 只用它交出动作，见下表 | 工具返回**之后**，检查当前会话先前召回的事实有没有被改过；有变化才把更正交给模型。 | 开头的自动召回仍可正常工作，但模型可能继续用旧值。它还把刚跑完的那一步（工具名和输入的开头）交给服务，把消息没带出来、和这一步有关的事实补给模型，见 [ARCHITECTURE.md](ARCHITECTURE.md) 的「动手时再查」。这个钩子不保存工具结果。 |
| `Stop` | Codex、ZCode、Claude Code | 一轮结束时，把 agent 最后那句回复交给 Ledger，留给你下一条消息用一次。「第二个吧」「就按你说的改」单独看不出在说什么，和那句回复连起来才查得到该用的事实。 | 这类话找不到相关事实，其余照常。回复只放在服务的内存里，不存库、不写日志、不进上下文；一天没用就清，疑似带凭据的整句不用。这类短话原来不查，现在要多等一次精排（约 0.3 秒）。 |
| `SessionStart` | Codex、ZCode、Claude Code | 只在客户端压缩完上下文时跑（`compact`）：前面给过的记忆跟着旧内容没了，把最近几条消息用过的再给一次，连同常驻记忆。 | 压缩以后，Ledger 还当模型看得见那些事实，几条消息之内不再给；常驻记忆要等到第 30 条消息。 |

例如，你发消息时，助手记得“周五交稿”；它运行工具期间，你在另一个客户端把日期改成了周四。`UserPromptSubmit` 负责把“周五”带进来，`PostToolUse` 负责在工具返回后把“已改为周四”告诉它。

**其他客户端叫什么？** 下列名字由各自插件处理，不要照着 Codex 的 `hooks.json` 手动添加。

| 客户端 | 消息进入时 | 工具调用前或执行时 | 工具返回后 |
|---|---|---|---|
| [Hermes](#hermes) | `on_turn_start` 判断消息来源；`prefetch` 取回记忆 | `pre_tool_call` 在 MCP 模式下关联当前会话并传递审批模式；使用插件工具时发起写入审批 | `transform_tool_result` 把事实更正、和刚做的那一步有关的事实附在工具结果后 |
| [OpenCode 2](#opencode) | `prompt` 把召回结果放进当前会话 | `execute.before` 检查本次写入是否需要确认；`evaluate` 处理 Ledger 的权限询问，不覆盖显式拒绝规则 | `execute.after` 在工具成功返回后附上事实更正 |
| [DeepSeek Harness](#deepseek-harnessdsh) | `subagent/start` 标记子代理；`agent/pre-step` 为符合条件的新消息召回 | `tools/pre-execute` 处理写入确认；`tools/execute` 把需要区分会话的记忆读写算到发起调用的会话 | `tools/post-execute` 把事实更正交给当前会话 |
| [Antigravity](#antigravity) | `PreInvocation`（`invocationNum` 为 0）召回 | 没有；写入确认见下面 Antigravity 一节 | `PostToolUse` 把刚做的那一步交给服务就走；下一次 `PreInvocation`（`invocationNum` 大于 0）把事实更正、和那一步有关的事实交给模型 |

**agent 的上一句和刚做的动作，各由谁交**

| 客户端 | agent 的上一句回复 | 动手时交什么 |
|---|---|---|
| Codex、ZCode、Claude Code | 交：`Stop` 钩子在一轮结束时报给 `/v1/replied`，留给下一条消息 | `PostToolUse`：工具名和输入的开头，改过的文件 |
| Hermes | 交：`sync_turn` 收下，`prefetch` 随下一条消息带上（`before`） | `transform_tool_result`：同上 |
| OpenCode、DeepSeek Harness | 没有，召回请求带 `unheard: true` | 只来问有没有更正，不交动作 |
| Antigravity | 钩子的字段里没有，默认带 `unheard: true`；用户打开 `recall.antigravity_reply` 后，由 `PreInvocation` 从这个对话自己的记录末尾取（`before`），见 [Antigravity](#antigravity) 一节，取不到的仍带 `unheard: true` | `PostToolUse`：同上，带 `later: true`，下一次 `PreInvocation` 来取 |
| 只接了 MCP 的客户端（WorkBuddy 等） | 没有自动召回 | 没有 |

`unheard` 只有 4B 档位用：消息可能是接着上一句说的，服务却不知道上一句是什么，给事实的线可以另设，见 [ARCHITECTURE.md](ARCHITECTURE.md) 的「4B 档位」。

自动召回命中时，`/v1/recall` 的 `indicator` 包含条数和前三条事实的标题。适配器通过宿主的钩子输出或召回指示器传递这行提示，
显示位置由宿主决定。提示与模型收到的记忆正文分开传递。

| 客户端 | 通道 | 状态 |
|---|---|---|
| Codex 桌面端 | 钩子输出的 `systemMessage` | 对话内直接提示尚未支持。当前桌面端将这类消息放在回复下方的「更多操作 → Hook stats → Run history」的钩子详情中 |
| Claude Code | 钩子输出的 `systemMessage`，显示为一条钩子消息 | 按官方钩子文档；未实机看过 |
| ZCode | 钩子输出的 `systemMessage` | 官方文档没写这个字段，只写了不认识的字段会被忽略：显示与否未实测，不影响召回 |
| Hermes | 核心自带的召回指示器（`recall_status`），只有条数，没有名字 | 需要带召回指示器的 Hermes；未实机测 |
| OpenCode、DeepSeek Harness | 无 | 插件接口里没找到给用户显示消息的入口，没做 |

**看到 `Ledger hook missing` 怎么办？** 例如 ZCode 只报 `PostToolUse ... Ledger hook missing`，缺的是工具返回后的更正通知，不是事实库丢了。运行 `agents-memory-ledger agents install zcode` 补上，再在 ZCode 新开任务或 `/reload`；工作区配置还要在「设置 → 钩子」里信任它。Codex 的钩子缺失则运行 `agents-memory-ledger agents install codex`，重启 Codex 后在 `/hooks` 里信任。最后运行 `agents-memory-ledger doctor` 检查登记状态。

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

以及 `hooks.json` 里的五个钩子，超时都是 8 秒：

- `UserPromptSubmit`：一条命令，`<agents-memory-ledger 的 python.exe> -m agents_memory_ledger.adapters.codex_hook --agent codex
  --data-dir <数据目录>`。Codex 把整个事件从标准输入交给它，它按事件决定这一轮算什么，去召回，把 Codex 格式的
  `additionalContext` 打印出来。Codex 对运行中插进来的话也跑这个钩子，带的是同一个 `turn_id`；服务据此认出插话，不召回。
  Windows 上，路径含空格或命令解释器特殊字符时，安装器将路径编码后以独立参数交给同一个命令钩子。
  消息长到服务不收（超过 52 万字符，或者请求超过 1 MB，纯中文约 16 万字）时，先去掉宿主包在里面的内容，再只送两头，
  截口那一行不留：半截的密钥没人认得出来。
- `PreToolUse`：只匹配本服务的工具（`matcher` 为 `^mcp__agents_memory_ledger__`），以命令读取宿主从标准输入送来的事件。`bypassPermissions` 下为该会话的调用号、工具和完整参数登记一次性授权。适配器用 `_meta.sessionId`、`_meta.callId` 与实际参数向服务核对。旧的 MCP 钩子入口不能发放授权。
- `PostToolUse`：每次工具调用之后调用 `updates_after_tool`（`mcp_tool`），传 `session_id`、`turn_id`，和刚跑完的工具的 `cwd`、
  `tool_name`、`tool_input`：它写了哪个文件（事实的文档被它自己改了，不再当成别人改的告诉它），和这一步有关、消息没带出来的事实。最近一条消息召回的
  事实被别人改了时，返回的 `additionalContext` 写着它现在的样子，Codex 在下一次模型请求之前加给模型。
- `Stop`：一轮结束时，同一条命令读事件里的 `last_assistant_message`，连同轮次号交给服务的 `/v1/replied`，下一条消息召回时用一次就清；
  一天没人用也清。后面已经来过新消息的那一轮，回复晚到了不收；轮次号没见过的算最新，因为 Codex 会自己开轮次（目标续跑、
  别的 Agent 来信），那些轮次没有消息。同一个会话号开两个窗口时服务分不出是谁说的，会用到另一个窗口的回复。
  再来的那条是「好」「继续」这类不用查的，也算用掉。超过 20,000 个字符的不带，服务没在运行就算了，不为它启动。子代理
  结束时 Codex 发的是 `SubagentStop`，不会走到这里；事件里要是有 `agent_id`，也不带。Codex 不许这个钩子输出普通文字，
  所以打印 `{}`；读不懂的事件什么都不打印。两种都不会让 Codex 接着干。
  分不出来的一种：退回去改写一条旧消息再发，会接在「对它旧版本的回答」后面查。
- `SessionStart`：`matcher` 是 `compact`，只在 Codex 压缩完一个会话时跑，平常开新会话、接着旧会话都不跑。同一条命令请求 `/v1/compacted`，
  把最近几条消息给过的事实和常驻记忆作为 `additionalContext` 打印出来；一轮中间自动压缩的，Codex 直接交给接下来的那次请求。
  服务没在运行就把它启动：给过什么记在库里，换一个服务进程也还扣着。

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
钩子和一轮结束时的钩子（`doctor` 会提示缺哪几个），之后要在 `/hooks` 里信任新的那几个。Codex 按钩子排在第几个来记信任，
所以重装时我们的钩子留在原位，没变的不用再点；`agents remove codex` 会让排在它后面的钩子前移一位，那几个要重新信任。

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
- **读取额度和会话**：`fact_store get` 每条用户消息最多读 10 条。Codex 每次 MCP 调用都在 `_meta.sessionId` 带会话号，和钩子里的是同一个（`codex-rs/core/src/mcp_tool_call.rs`），适配器按它记读取和写入属于哪个会话，同时开几个窗口时额度和更正也不串。
- **旧的 `hermes_shared_memory`** 和它同时登记会每轮召回两次：`agents-memory-ledger agents remove bridge`。
- 配置被别的工具覆盖后，再执行一次 `agents-memory-ledger agents install codex`，或 `agents-memory-ledger doctor --fix`。

没有做成 Codex Plugin 包，走的是直接登记这条路。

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
  全自动。插件生成随机调用号，把会话、工具和参数通过 `POST /v1/approvals/grant/<调用号>` 登记，成功后附上调用凭据。服务在预览时精确核对并消费一次，日志记 `decided_by=host_policy`。Hermes 没有这个判断函数
  （更旧的版本）时照常问。
- `--tools plugin`：走 Hermes 原生的批准提示，全自动时它自己放行，日志里记成 `decided_by=user`，分不出是谁批的。

### 插件做什么

| Hermes 调用 | 插件做什么 |
|---|---|
| `prefetch` | `/v1/recall`，带 `prefiltered`（Hermes 已按自己的规则跳过寒暄）和 `on_turn_start` 记下的来源，返回不带包裹的原文由 Hermes 包裹 |
| `on_turn_start` | 判断这一轮是谁开的，`prefetch` 用同一个结果：打了补丁的 Hermes 给 `turn_origin`，`"person"` 是人、别的是后台；官方 Hermes 不给，作者是机器人、或正文以 Hermes 自己的通知开头（`[IMPORTANT: `、`[Background process `、`[ASYNC DELEGATION COMPLETE`、`[Continuing toward `、`[System: ` 等，都是 Hermes 源码里的常量）的算后台，其余是 `unverified`。后台的不召回；人发的和放行的 `unverified` 告诉服务来了新消息（读取额度重置，上一条的事实集合作废） |
| `on_session_switch` | 换了会话就丢掉 agent 的上一句。`reason` 是 `compression` 时会话还是那个，上一句留着，并记下这个会话压缩过；等它自己的下一个工具结果、或者下一条消息的召回要交给模型时才请求 `/v1/compacted`（`standing: false`，常驻记忆在系统提示里），拿到的接在那后面，只给一次。子代理的工具、通知开的轮次不领。网关的 `/compress` 和自动清理用一次性的压缩器，不通知插件，压完几条消息之内还是当给过 |
| `system_prompt_block` | `/v1/system-prompt`；默认方式下再加一句，告诉模型记忆工具在这里带着 `mcp__agents_memory_ledger__` 前缀 |
| `get_tool_schemas`、`handle_tool_call` | 默认方式下不提供工具。`--tools plugin` 时：`/v1/tools`、`/v1/tools/call` |
| `transform_tool_result` 钩子 | 两种方式都有：任何工具的结果进入上下文之前问 `/v1/updates`，最近一条消息召回的事实被别人改了时，把更正接在结果后面；刚做的那一步带出了消息没带出来的事实时，也接在后面 |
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
- `sync_turn` 只留住这一轮的回复，随下一条消息发给服务，两句合在一起查一次就丢（「第二个吧」这种话单独查不出东西）；中断的一轮没有回复可带。
- **没有的东西**：每轮之后和会话结束时的自动抽取；桌面端记忆面板的设置、事实目录预算显示、记忆体检、
  阈值校准、本地模型部署。这些是日常版插件在 Hermes 侧的功能。

## OpenCode

只支持 OpenCode 2；插件接口和 OpenCode 1 不兼容。**Windows OpenCode 2.4.3 的 K2 验收通过（7 项）**：插件自动发现及 MCP 连接、首轮自动召回、轮中更正、普通模式拒绝和允许一次、自动模式改写和删除。验收用真实 OpenCode 进程、隔离库和确定性模型替身；普通模式通过真实权限 API 回答，未实测按钮。另用真实模型验证过首轮召回。

**桌面兼容通过（同版本本地后端源码核对，未实测桌面 UI）**。OpenCode Desktop 2.4.3 用随包 CLI 启动同一后端；加载下面这一个 Ledger 插件即可复用 CLI 的自动召回、工具后更正和审批钩子，**不需要另写或单独配置桌面钩子**。只登记 MCP 不会加载这些钩子。桌面端用自己的自动批准设置，不继承 CLI 的 `--auto` 参数。

冷启动后立即运行 `plugin list --standalone` 或 `mcp list --standalone` 可能过早返回空列表；在同一运行实例里等插件加载后再检查。

```powershell
agents-memory-ledger agents install opencode    # --opencode-home 指定 OpenCode 的设置目录
```

装的是一个插件目录：`%USERPROFILE%\.config\opencode\plugins\agents-memory-ledger\`（设了 `XDG_CONFIG_HOME` 时在它下面的
`opencode\plugins`），里面是 `server.js`、`package.json` 和写着数据目录、Python 路径的 `settings.json`。OpenCode 会自己
发现并加载插件目录，不用改 `opencode.json`；装完不生效时执行 `opencode service restart`。卸载：`agents remove opencode`，
删掉这个目录，插件登记的 MCP 服务器也随之消失。

插件做的事：

- **登记 MCP 服务器**：用 OpenCode 的插件接口登记 `agents_memory_ledger`（`--agent opencode`），设 `codemode: false`，
  让模型直接按名字调用工具（`agents_memory_ledger_fact_store` 等），下面的工具钩子才看得到每次调用。适配器从每次调用
  的 `_meta["ai.opencode/sessionID"]` 拿会话号。
- **每条消息召回**：`prompt` 钩子在消息进入会话前召回，结果写进这个会话的指令条目（键 `agents-memory-ledger`，模型看到
  `<context key="agents-memory-ledger">`），不改你的消息正文，也不破坏提示缓存。OpenCode 把新值说成取代旧值，所以条目
  开头写明「之前召回的事实仍然有效，除非这里或更正里出现了更新的版本」；这一条什么都没召回时保留上一次的内容。子代理
  会话（有父会话）里的消息按 `background` 不召回。OpenCode 说不清消息是谁发的，其余按 `unverified`。这个指令条目接口在
  OpenCode 里标着「实验」，以后可能要改。
- **工具后更正**：`execute.after` 钩子在每个工具成功返回后问一次服务，召回过的事实被别人改了，就把更正接在结果后面。
- **改写和删除的确认**：调用之前插件先问服务要不要确认；要的话走 OpenCode 自己的权限提示（动作 `agents_memory_ledger`，
  不提交可持久化的授权规则，允许只对这一次有效）。OpenCode 默认放行没有规则管的动作，插件的
  `evaluate` 钩子把这个动作改成询问；你写的 `deny` 规则照样生效。允许之后插件告诉服务「宿主批准了这一次调用」
  （`POST /v1/approvals/grant`），适配器执行时不再弹表单，日志记 `decided_by=host_policy`。拒绝时这一步结束，不写入。
  - OpenCode 的**自动模式**（`--auto`、命令面板的自动批准、桌面端的自动批准）会自动回答权限提示，记忆的改写和删除
    也就不问、直接执行。`opencode run` 不带 `--auto` 时会拒绝。
  - **TUI 的权限提示只显示「Call tool agents_memory_ledger」**，看不到改动内容，也不显示「总是允许」。桌面端和网页端按源码会显示预览；
    桌面端即使显示「总是允许」，对这项请求也不会保存规则，因为请求不带 `save`。
  - 插件没加载、或者授权没送到时，适配器退回自己问：发一个带一个必填「是／否」字段的表单，OpenCode 显示成两个选项、
    点一下就回答；不过 OpenCode 的自动模式不会代答这种表单。

OpenCode 自带一个默认关闭的 `home_memory` 特性（在 home 目录里按文件存记忆）。两者都开会各存各的，建议只用一个。

## ZCode

ZCode 的 `UserPromptSubmit` 同步进程钩子在提示词送进模型前召回。2026-12-02 用户实测通过。默认装进用户级配置
`~/.zcode/cli/config.json`（所有项目）；`agents install` 不写名字时，找到 `.zcode` 目录也会装：

```powershell
agents-memory-ledger agents install zcode
```

装好后新开任务或发 `/reload`。装进某个工作区（`--zcode-config '<工作区>/.zcode/config.json'`）时，还要在 ZCode 的
**设置 → 钩子** 里信任 Ledger 的工作区钩子。装过一次之后，不传 `--zcode-config` 就沿用记下的那个配置；从测试工作区换到用户级：
先 `agents remove zcode`（从记下的工作区里移除并忘掉它），再 `agents install zcode`。`agents list` 和 `doctor` 检查写入
状态，`doctor --fix` 能把被关掉或改坏的钩子装回去；`agents remove zcode` 只移除 Ledger 的钩子，不动原有 MCP 和其他钩子。
修改现有配置前会留一份 `config.json.agents-memory-ledger.bak`。手工编辑时请使用标准 JSON（不要加注释或尾逗号）。

钩子复用 `agents_memory_ledger.adapters.codex_hook` 的 JSON 输入输出，以 `--agent zcode` 请求 Ledger，
把命中的 `additionalContext` 交给 ZCode。宿主无法可靠标记来源时按 `recall.unverified_turns` 处理；没命中就不注入。
同一条命令也用作 `PostToolUse` 钩子。每个工具成功后，它会把本会话已召回事项的更正作为 `additionalContext` 加到工具结果中，每处改动只报告一次。子代理的工具也会收到这个会话的更正。这个钩子每次启动一个 Python 进程（本机约 0.1 秒），服务未运行时直接返回。
**MCP 工具是独立配置**：按[其他 MCP Agent](#其他-mcp-agent)的方式添加 stdio 服务器，`--agent` 填 `zcode`，
如果用的是非默认库，再传 `--data-dir`。已经登记过的服务器不必重加。

一轮结束时的 `Stop` 钩子也是这条命令：把 `last_assistant_message` 交给服务，下一条消息召回时用一次。它只打印 `{}`，ZCode 对此不做任何事。
这句留在服务的内存里：没登记 MCP、只装了钩子的，服务空闲 60 秒就退出，留着的也就没了。
Codex、ZCode 和 Claude Code 的这个钩子都是照官方文档和公开源码写的，还没有在真的宿主里跑过；装好以后看一眼服务日志里有没有 `POST /v1/replied`。

`SessionStart` 钩子（`matcher` 是 `compact`）也是这条命令，压缩完上下文以后把给过的事实再给一次。ZCode 的钩子文档只写了 `startup`、`resume`
两种来源，插件教程的例子里另有 `compact`：它压缩时到底发不发，没有在真的 ZCode 里看过。不发的话这个钩子一次都不跑，别的照常。

对需要确认的写入，Ledger 给 ZCode 一个必填的 Yes/No 字段。只有明确选择 **Yes** 才执行；**No**、拒绝、取消或空响应都不执行。
确认文字末尾多一句「只有选择『是』才会执行……」，和整段确认一样按 `approvals.language` 出英文或中文（适配器启动时读）。
只要 ZCode 随工具调用提供会话和轮次编号，同一轮、同一操作不会再弹 Ledger 的确认；用户下一轮重新提出时可以再问。适配器也按这个会话号记写入和读取属于哪个会话（和钩子给的 `session_id` 是同一个号），同时开几个会话时更正不会发错。
安装并信任 `PreToolUse` 后，ZCode 只在 `mcp__agents_memory_ledger__.*` 调用前报告当前会话的权限模式。
在自主模式（`guarded`）和完全访问（`yolo`）中，钩子放行现有事实的改写、纠正和删除；适配器用 MCP 元数据核对会话号，按 `host_policy` 执行并记入审计。版本校验仍然生效。
普通模式（`build`）、规划模式和未知模式的下一次 Ledger 调用会撤销免问状态。旧安装可用 `agents install zcode` 补上钩子后重新加载。

## DeepSeek Harness（dsh）

照 DeepSeek 官方 `dsh` **0.2.2-rc.5** 的源码写成（`deepseek-ai/deepseek-harness`）。dsh 还是开发者预览，它自己写明会有破坏性
改动，换版本后要复核。2026-12-02 在 Windows 的 dsh 0.2.2-rc.5 Web 上实机验收（隔离事实库，模型用确定性替身）：插件和 MCP 加载、首轮自动召回、审批卡（显示原来和改成的内容，「拒绝」「允许一次」）、完全权限下的改写和删除都通过。同日用真实订阅模型在 Web 上验证了轮中更正：别处改写后，同一轮的下一次工具结果带上更正，模型改用新值。**子代理还没在实机上测**。

```powershell
agents-memory-ledger agents install dsh    # --dsh-home 指定 dsh 的主目录（默认 DSH_HOME，否则 %USERPROFILE%\.dsh）
```

它把一个 Cordis 插件（`index.js`、`package.json`）复制到 `<dsh 主目录>\agents-memory-ledger\`，再在数据目录里写出
`dsh-cordis-patch.yml`：两行配置，一行用 dsh 自带的 `@deepseek-ai/dsh-mcp-client` 登记 `agents_memory_ledger`
（`--agent dsh`），一行按文件地址挂载插件。dsh 的 `cordis.patch.yml` 本程序只读不写：把这几行粘进
`<dsh 主目录>\cordis.patch.yml`（对所有档案生效）或某个档案的 `profiles\<档案>\cordis.patch.yml`，然后重启 dsh。插件按绝对的
`file:///` 地址挂载，粘进哪一个都能加载，也不用 `dsh plugin add`。`agents list` 和 `doctor` 会看插件副本在不在、有没有哪个
补丁文件挂上了它。卸载：`agents remove dsh`，再把那几行从补丁文件里删掉。

插件做的事：

- **每条消息召回**：`agent/pre-step` 在这一步之前召回，结果作为一条用户角色的上下文消息（来源 `agents-memory-ledger`）接在这一步
  的消息后面，写进 dsh 的会话记录。子代理（`subagent/start` 报过的）的任务按 `background` 不召回；运行中插进来的话还在同一轮，
  不召回。dsh 说不清消息是谁写的，其余按 `unverified`。
- **工具后更正**：`tools/post-execute` 在每个工具之后问一次服务，有更正就作为附加上下文放进结果之后。
- **记忆工具按会话执行**：dsh 的 MCP 客户端调用工具时只发工具名和参数，不带会话号，dsh 也不许钩子改参数；经过适配器的调用只能
  算在 dsh 最近有消息的那个会话上。所以和会话有关的四个工具（`fact_store`、`fact_feedback`、`fact_experience`，以及模型主动调用
  的 `recall`）由插件在 `tools/execute` 里自己执行：带着发起调用的会话号（`agent.session.header.id`）直接请求服务，结果按 dsh
  处理 MCP 结果的格式交回（同样的 JSON 文本，失败时同样的 `Error: …`）。不管开几个会话、几个 dsh 进程，读写、读取额度和更正都
  算在发起调用的那个会话上。`memory_status` 等其他工具仍由适配器执行，适配器也照旧列出工具、拉起服务。
- **改写和删除的确认**：执行之前（`tools/pre-execute`），插件按这个会话问服务要不要确认；要的话调 dsh 自己的审批
  （`ctx.approval.request`），审批卡片里显示我们的预览（`displayReason`），同意后插件凭这次预览拿到的确认执行，日志记
  `decided_by=host_policy`；拒绝时这次调用被拒，模型收到「没有获批」。确认放在执行之前，因为 dsh 在这一步给审批计时、处理取消，
  执行那一步还受工具超时限制。
  - **全自动**：会话的审批策略是 `never` 时（`danger-full-access` 预设等），插件不问、直接执行。dsh 原意是 `never` 一律拒绝，
    Ledger 按 Codex、Hermes 的全自动模式处理。
  - 用了 `auto` 预设时，dsh 的自动评审替人回答审批，照它的结论执行或拒绝。
  - 预览时不用确认、执行时却要确认了（或者预览没得到回答），插件不执行，告诉模型重新提出这次改动。没有审批服务时一律拒绝，和 dsh
    自己对待要确认的调用一样；dsh 的基础包都带审批服务。
- **服务没在运行时**：插件连不上服务（被停掉或崩溃）时，这次调用交给适配器，由它拉起服务并执行：这一次按 dsh 最近的会话算，要确认
  时由适配器自己问（Windows 上是本地对话框，其他系统上留给用户用 `agents-memory-ledger approve` 确认），不会不问就执行。服务起来之后，调用又由插件按会话执行。不属于哪个
  Agent 的调用（没有会话号）也交给适配器。
- dsh 的 MCP 客户端会清掉名字含 `KEY`、`TOKEN`、`SECRET`、`PASSWORD` 和 `DSH_` 的环境变量，适配器靠 `--data-dir` 找数据目录，
  不受影响。

## Antigravity

安装：`agents-memory-ledger agents install antigravity`，然后重启一次 Antigravity。不写名字的 `agents install` 和 `setup` 不装它：`~/.gemini` 还有别的 Google 工具在用，只在点名时才写。配置目录默认是 `~/.gemini/config`，别的位置用 `--antigravity-home` 指定。

安装器往两个文件里各写一项，文件里别的内容保留，第一次改动前留 `.agents-memory-ledger.bak`：

| 文件 | 写入的项 | 作用 |
|---|---|---|
| `mcp_config.json` | `mcpServers.agents_memory_ledger`，用 stdio 启动 `python -m agents_memory_ledger.adapters.mcp --agent antigravity --data-dir <数据目录>` | 记忆工具 |
| `hooks.json` | `agents-memory-ledger-recall` 的 `PreInvocation` 命令钩子，运行 `python -m agents_memory_ledger.adapters.antigravity`，超时 10 秒 | 自动召回、事实更正，和刚做的那一步有关的事实 |
| `hooks.json` | 同一项里的 `PostToolUse`，同一行命令，超时 5 秒；`matcher` 只听跑命令的 `run_command`、改文件的 `write_file` 和 `edit_file`，加上它们停用了的旧名字 | 把刚做的那一步交给服务去查 |

钩子在程序包里。以后重装或升级程序，钩子跟着更新，不用重启；只有 `hooks.json` 里的登记变了才要再装一次：以前装的没有 `PostToolUse` 这一条，召回照旧，`agents list` 写 `outdated`，`doctor` 给一条警告，重跑一次安装命令（或 `doctor --fix`）再重启 Antigravity 就有了。以前手写的 `scripts/antigravity_memory_hook.py` 装好之后就不再被调用，可以删掉。Python 或数据目录的路径里有空格、引号这类 shell 字符时，安装器会拒绝：Antigravity 照原样运行这行命令，没法替一个不知道是哪种的 shell 加引号。

动手时再查要分两步，因为 Antigravity 的 `PostToolUse` 不能往模型那里加话（输出只认 `overwriteResult`）：

1. 工具跑完，`PostToolUse` 把工具名和输入的开头交给服务就退出，不等结果；服务在后台查。只看看的命令、失败的工具、子代理的工具（`rootConversationId` 和 `conversationId` 不同）不查，每轮的名额和别的客户端一样，见 [ARCHITECTURE.md](ARCHITECTURE.md) 的「动手时再查」。更新了程序、服务还没重启时不交：旧服务当场就把话答回来，而这个钩子交不到模型手里。
2. 下一次调模型前，`PreInvocation` 来取。还在查就等，最多 2 秒；等不到的留到再下一次，交出去之前不算给过。来了新消息，没取走的作废。

工具名和参数名照[官方文档](https://antigravity.google/docs/hooks/)（2027-01-02 看的），不认识的当没有；这两步还没在真的 Antigravity 里跑过。

**agent 的上一句可以从对话记录里取（`recall.antigravity_reply`，默认关）。** 关着时一份记录也不打开。「第二个吧」要和 agent 刚说的那句连起来才查得到，而这两个钩子都没有那句话的字段，只有 `transcriptPath`：这个对话的记录文件。打开以后，每条新消息召回之前，钩子在那份记录里找一句话。

- **怎么开**：在 `memory.toml` 的 `[recall]` 下写 `antigravity_reply = true`，再跑一次 `agents-memory-ledger service stop`，下一个客户端用新设置把服务启动起来就生效。改回 `false` 同样。`recall.enabled = false` 或 `unverified_turns = "refuse"` 时，开着也不读。
- **读什么**：你这条消息之前，agent 收尾时对你说的最后一段话（`MODEL` / `PLANNER_RESPONSE`、`DONE`、有 `content`、没有 `tool_calls` 的那一行）。随召回请求交给服务，和别的客户端一样处理：只留头尾 400 个字，疑似带凭据的整句不用，不存库、不写日志、不进上下文。记录里 Antigravity 自己截短了的，用剩下的；超过 20,000 字、或和你这条消息加起来超过 150,000 字的不交。
- **不读什么**：思考过程、工具调用和工具输出、系统消息、压缩摘要。文件是从末尾往前分块读的，找到就停，最多往前 1 MB；这些行读到了就跳过，不解析也不留。你自己的上一条消息只用来认出这一轮从哪里开始。
- **找不到就当没有**：上一轮 agent 没说完就被打断，不会拿更早一轮的来顶。文件没有、格式不认识、超过 1 MB 还没找到，都照常召回，只是没有上一句。
- **只开这一个文件**：事件里的路径必须正好是 `~/.gemini/<antigravity、antigravity-cli 或 antigravity-ide>/brain/<这个对话的编号>/.system_generated/logs/transcript.jsonl`（装到别的目录时跟着 `--antigravity-home`），不是就不开。子代理的对话不读。

记录里每行有哪些字段，官方文档没写，只写了文件在哪；上面这几个是 2027-01-02 在一台真机上核对过字段名的。改了格式的话，要改的地方只有 `adapters/antigravity.py` 的 `_said_before`。

Antigravity 的实测限制，钩子都已处理：

- **钩子输出不能带 `metadata`。** Antigravity 遇到不认识的字段会丢掉整次注入，所以输出里只有那条系统消息。召回提示条（`indicator`）不显示，模型照常收到完整的 `<memory-context>`。
- **后台任务结束时不重复召回。** 这时 Antigravity 也会以 `invocationNum` 0 调用钩子，`lastUserInput` 还是上一条用户消息。钩子用这条消息的哈希作为 `turn_id`，同一个轮次服务只召回一次。代价是同一句话连续发两次时，第二次不召回。
- **写入时用 JSON 文本传 `expect`。** Antigravity 的 `call_mcp_tool` 经由一个字符串传递 ID 和修订号，避免依赖嵌套对象的动态键。比如刚读到 #42 的 `rev` 为 7，传 `"expect":"{\"42\":7}"`。批量操作把各条记录放在同一个映射里。适配器仍接受缓存旧定义的客户端发来的对象。升级后重新连接 MCP 或重启 Antigravity，确认 `fact_store` 的 `expect` 显示为 `string`。其他客户端继续用对象。
- **工具参数里的整数可能变成浮点数**（经过 protobuf Struct）。MCP 适配器只还原精确范围内的整值浮点数。版本仍由服务逐条核对，冲突时重读记录再决定怎么写。
- **没有表单确认，也不报告权限模式。** Windows 上，改写和删除由 Ledger 弹本地对话框确认。Linux 和 macOS 上没有对话框：Agent 会收到「还没执行，请用户在终端里跑 `agents-memory-ledger approve`」，你在那里看到改动的内容，按 y 才执行，10 分钟内有效（`approvals.token_seconds`）；没有终端时这个命令会拒绝，Agent 顺手代跑多半跑不成；但这不是安全边界，能自己开伪终端的程序拦不住，靠的是告诉 Agent 不要代跑。要在 Antigravity 里不问就改、删，在 `memory.toml` 的 `[approvals]` 下写 `unasked_agents = ["antigravity"]`，重启服务后生效。这一项连永久删除也一并放行。

检查和卸载：`agents-memory-ledger agents list` 显示 MCP 和钩子各自的状态；`doctor` 发现缺失或被改动会报错，`doctor --fix` 可以补回。`agents-memory-ledger agents remove antigravity` 只拿掉这两项，然后重启 Antigravity。

## WorkBuddy

在 WorkBuddy 5.11.3 Windows 桌面端，通过「自定义连接器」使用用户级 `~/.workbuddy/mcp.json`。
按[其他 MCP Agent](#其他-mcp-agent)的命令在 `mcpServers` 中添加 `agents_memory_ledger`：`type` 为 `stdio`，`--agent` 填 `workbuddy`，保留其他服务器。新任务调用 `memory_status`，确认返回 `ok: true`；无需关闭严格模式，也不用依赖项目级配置。

记忆增删改查可以正常使用。要主动检索时可让 Agent 调用 `recall`，这个接法不安装自动召回钩子。改写和删除由 Ledger 的 Windows 本地弹窗确认，「完全访问」下也一样，细节见下面的实测记录。

> [!IMPORTANT]
> **兼容性极差：拒绝兼容，暂不考虑继续投入适配。** WorkBuddy 不列为 Ledger 正式支持的客户端。下列内容仅记录通用 MCP 的实测能力和限制，不代表正式适配。

**记忆增删改查可用。** WorkBuddy 5.11.3 Windows 桌面端通过本地 STDIO MCP 接入 Ledger，支持按需检索，不支持首轮自动注入或轮中更正。**审批交互体验极差**：改写、删除不兼容客户端原生确认 UI。

| 项目 | 实际行为 |
|---|---|
| 按需检索 | **只支持用户在当前对话发提示词，请 Agent 调用 Ledger 的 `recall`**。例如：「当回答确实依赖用户以前提供的信息，且当前对话里没有答案时，先调用一次 Ledger 的 recall；没命中就继续，不重复查。」这不是首轮自动注入。 |
| 向量检索／小模型精排 | `recall` 走 Ledger 的检索引擎，不是按 ID 直接读库。Ledger 服务端开启向量检索和小模型精排、相应模型就绪时，工具调用可用上这两层，不需要 WorkBuddy 另外配置模型。WorkBuddy 隔离库实测命中走的是词法检索，未实测这两层。 |
| 额外提示词／钩子 | **本接入不添加额外的系统提示词或常驻召回规则，也不安装 Ledger 钩子**。上面的示例仅供用户在聊天里手动发送，不放进全局提示词或自动投递任务。 |
| 上下文记忆过期后的更新投递 | **不支持轮中插入更新**。已进入上下文的事实后来被改写或删除，Ledger 不会把更正插入 WorkBuddy 正在运行的对话；需要最新值时另行查询。 |
| 确认表单／界面 | **不兼容 WorkBuddy 客户端原生确认 UI**。由 Ledger 另起 **Windows 本地弹窗**，不是 WorkBuddy 内的审批。 |
| 表单是否有歧义 | **无歧义**。「是／否」明确，但需要离开客户端处理弹窗。 |
| 完全访问是否免问放行 | **否**。切到「完全访问」后仍会弹出同一个 Windows 确认框；点「是」后可正常执行。 |

当前桌面版的本地 STDIO MCP 连接没有声明表单询问能力，也未发现可供 Ledger 接收逐次授权的受支持接口。因此，**这版客户端不支持 Ledger 接入原生审批，也不支持 Ledger 随「完全访问」免问放行**。此结论仅适用于上述版本和 Windows 接入；不代表其他平台也有本地弹窗兜底。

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
| `fact_store`、`fact_feedback`（以及开启时的 `fact_experience`） | 引擎原有的工具，定义和 Hermes 里相同。说明由服务改写（`src/agents_memory_ledger/toolface.py`）：`fact_feedback` 只按用户对一条事实的说法打分，不让模型用过就打；`fact_store` 的 `expect` 要求按编号改事实的动作都带上读到的版本（见 [ARCHITECTURE.md](ARCHITECTURE.md#一次需要确认的写入) 第 0 步）。检索、读取、新增、改写、历史、合并、删除都是 `fact_store` 的动作 |
| `recall` | 没有提交前钩子的 Agent 让模型在任务开始时调用。`--agent` 是 `codex`、`claude-code`、`zcode`、`hermes`、`dsh`、`opencode`、`antigravity` 时，宿主每轮已经自动召回，说明改成「用户要求查找时才调用」，免得没召回到东西的那一轮模型再查一遍 |
| `memory_status` | 服务是否健康、事实数量、在线客户端 |

另有三个不列出的工具，只给 Codex 的钩子按名字调用，模型看不到也调不到：
- `prefetch_for_prompt`：旧的提交前钩子（`mcp_tool`），以 `unverified` 召回，返回格式是 Codex 的；现在的安装用 `agents_memory_ledger.adapters.codex_hook` 命令，只在路径不适合命令时才用它。
- `updates_after_tool`：工具调用后钩子，传 `session_id` 和 `turn_id`（子代理的轮次拿不到更正），返回格式是 Codex 的。
- `permission_mode_before_tool`：工具调用前钩子，见上面 Codex 一节。

改写和删除的确认：`--agent` 是 `codex`、`hermes` 时发不带字段的表单；别的名字收到带一个必填「是／否」字段的表单，回答
「是」才执行，只点接受、取消、拒绝都不执行。这是因为有的客户端会把不带字段的表单不显示就当成「接受」（OpenCode 2 就是），
那样改写和删除会不问就执行。

MCP 服务器进程要以你的普通用户身份运行，否则读不到令牌文件。它在沙箱里执行的命令读不到令牌，这是有意的。

HTTP 方式的 MCP 接入是预留能力，没有做。

## 自己写一个适配器

需要的只有本地 HTTP 接口（见 [ARCHITECTURE.md](ARCHITECTURE.md#接口)）。Python 里可以直接用
`agents_memory_ledger.client.Session`，它包办了下面第 1 到 3 步：

1. 读数据目录的 `service.json` 拿到地址和令牌文件路径；没有服务就拉起 `agents-memory-ledger service run --data-dir …`
   并等它应答。
2. `POST /v1/sessions/connect`，请求头带 `X-Agent-Id` 和一个本进程唯一的 `X-Agent-Instance`。
3. 按返回的间隔 `POST /v1/sessions/heartbeat`；收到 `404 unknown_session` 或 `401` 就从第 1 步重来。
4. 用户消息提交前 `POST /v1/recall`，把返回的 `context` 放进模型请求。失败或超时就不放，照常继续。宿主能担保
   这一轮是一个人新发的消息时写 `source: "person"`，认得出是后台的写别的值（服务不检索），说不清的写 `unverified`
   （按 `recall.unverified_turns`）；让模型主动查的工具写 `source: "explicit"`。拿得到 agent 上一句回复的，随请求带 `before`，或一轮结束时 `POST /v1/replied`；
   从来拿不到的带 `unheard: true`。每次工具调用之后 `POST /v1/updates`，
   把 `notice` 接在工具结果后面：事实的更正和没赶上的召回都从这里来。宿主的工具后钩子加不了话的，带 `later: true` 交了就走，下一次调模型前不带动作再问一次。`/v1/recall` 的回答里有 `acts: true` 时，把刚跑完的工具名和
   输入的开头写进 `doing`（子代理的工具不写），和这一步有关、消息没带出来的事实也会在 `notice` 里。压缩了会话的上下文以后，
   等到能往新的上下文里放东西的时候 `POST /v1/compacted`，把 `context` 放进去：压缩前给过的事实跟着旧内容没了，不说一声，几条消息之内不会再给。
5. 把 `GET /v1/tools` 返回的工具交给模型，调用时 `POST /v1/tools/call`。
6. 收到 `409 approval_required`：`POST /v1/approvals/preview`，把 `message` 显示给人，同意后
   `POST /v1/approvals/execute`。不同意就告诉模型没有获批、不要重试。其他错误把 `message` 原样交给模型：
   `409 changed`（版本对不上，或按编号改事实却没带 `expect`）给出需要重读的编号。模型用 `get` 或已结束事实的 `history` 取得修订号后再决定是否写入。
7. 退出时 `DELETE /v1/sessions/{instance_id}`。

## Claude Code

安装：`agents-memory-ledger agents install claude-code`，然后重新打开 Claude Code。无需配置 MCP 即可使用四项自动功能：提交消息时自动召回；工具返回时收到当前会话已召回事实的更正；下一条消息带上 agent 的上一句去查；压缩上下文以后把给过的事实再给一次。以前装过的要重跑一次这条安装命令，才有后两项。

安装器把 `UserPromptSubmit`、`PreToolUse`、`PostToolUse`、`Stop`、`SessionStart`（`matcher: "compact"`）合并进当前配置的 `settings.json`，使用 Claude Code 默认的 Bash 命令钩子。配置目录优先取 `--claude-home`、`CLAUDE_CONFIG_DIR`、该库上次登记的位置，最后才是 `~/.claude`。使用隔离配置时请指定对应目录。不会修改权限、代理、模型或 `disableAllHooks`。首次改动前备份原文件；重装不会重复添加本适配器的钩子。`Stop` 和 `SessionStart` 复用 `codex_hook`：分别在主线程每轮结束时上报 `last_assistant_message`（子代理带 `agent_id` 跳过），以及在上下文压缩后重新注入近期已给事实和常驻记忆。

Windows Claude Code 2.1.322 的 Auto 模式已通过读取、改写、回读和删除验收。验收记录：2026-12-05，Windows 上的 Claude Code 2.1.322 验收通过。Auto 自动放行了读取、改写和回读，回读结果与新值一致。改写和删除均已验证：Claude 放行后，Ledger 直接执行，审计记录为 `decided_by=host_policy`。

复现 Auto 自动放行读取和改写的配置：

| 位置 | 验收时的设置 |
|---|---|
| Claude Code 启动进程 | 环境变量 `CLAUDE_CODE_AUTO_MODE_SERVER=0`，启动参数 `--permission-mode auto`。这个变量仅在该次启动的进程环境中设置，由客户端发起安全分类请求。 |
| MCP 注册 | 服务器名 `agents_memory_ledger`，通过 stdio 启动 `python -m agents_memory_ledger.adapters.mcp --agent claude-code --data-dir "<数据目录>"`。 |
| Ledger 权限钩子 | `settings.json` 的 `hooks.PreToolUse`，matcher 为 `^mcp__agents_memory_ledger__fact_store$`。安装器使用安装环境的 Python 执行 `-m agents_memory_ledger.adapters.codex_hook --agent claude-code --data-dir "<数据目录>"`，超时 15 秒。两处使用同一数据目录。 |

安装器负责登记钩子，Auto 分类方式由启动 Claude Code 的配置决定。实现和回归测试见[钩子注册](../src/agents_memory_ledger/adapters/hosts/claude_code.py)、[权限上报](../src/agents_memory_ledger/adapters/codex_hook.py)、[MCP 调用核对](../src/agents_memory_ledger/adapters/approvals.py)及 [MCP 集成测试](../tests/integration/test_mcp_adapter.py)。

在 Auto 或 bypassPermissions 模式下，`PreToolUse` 将一次事实改写或删除的调用号和参数登记到本地 Ledger。Claude 自己决定是否放行。工具到达 MCP 后，适配器用 `_meta["claudecode/toolUseId"]` 和实际参数核对，匹配的调用只消费一次授权，日志记为 `host_policy`。普通模式、调用号缺失、参数被改动或授权过期时仍显示 Ledger 写入确认。

- **检查／修复**：`agents-memory-ledger agents list` 分别显示五个事件；`agents-memory-ledger doctor` 指出哪个钩子缺失，`doctor --fix` 可以补回。若提示 `disableAllHooks`，由你决定是否启用，安装器不会代改。
- **需要按需调用记忆工具**：在同一个 Claude 配置环境按安装输出 `next` 的 `claude mcp add --scope user …` 命令单独注册，再用 `claude mcp list` 检查；已有正确注册不必重复添加。
- **卸载**：`agents-memory-ledger agents remove claude-code`，然后重启。若还要删除手工注册的 MCP，在同一配置环境运行 `claude mcp remove --scope user agents_memory_ledger`。
