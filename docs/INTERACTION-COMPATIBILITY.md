# Agent 交互体验兼容性一览

各端的接入、自动召回和轮中更正见 [README 客户端兼容表](../README.zh-CN.md#客户端兼容表)。下表列出各客户端改写和删除记忆时的确认方式。各项以已验证的 Windows 接入为准；即使允许免问，写入仍受 Ledger 的版本校验约束。

| Agent | 确认表单／界面 | 表单是否有歧义 | 完全访问／全自动是否免问放行 |
|---|---|---|---|
| [Hermes](AGENT-ADAPTERS.md#hermes)（默认 MCP） | 客户端「是／否」问题 | **无歧义**。选「是」并提交才执行 | **是**，加载 Ledger 插件并开启 Hermes 全自动模式即可。 |
| [Codex](AGENT-ADAPTERS.md#codex) | 客户端「接受／拒绝」按钮 | **无歧义**。点「接受」即批准这一次 | **是**，完全访问模式下，安装并信任 Ledger 的 `PreToolUse` 钩子即可。 |
| [Claude Code 2.1.322](#claude-code) | Claude 决定是否放行工具调用 | 需要 Ledger 手动确认时，勾选 `Approve` 后提交 | **是**，需启用 Ledger 的 `PreToolUse` 钩子。Auto 放行本次调用后，Ledger 直接执行。 |
| [ZCode](AGENT-ADAPTERS.md#zcode) | 普通模式下，宿主的工具授权和 Ledger 的写入确认是两步 | 宿主提供「允许一次」等明确选项；Ledger 写入表单需选 Yes 并提交 | **是**，在自主模式或完全访问模式下，安装并信任 Ledger 的 `PreToolUse` 钩子即可。 |
| [OpenCode 2.4.3](AGENT-ADAPTERS.md#opencode)（终端） | 客户端原生权限提示 | **选项明确，但预览不足**。终端只显示工具名，不显示改了什么 | **是**，加载 Ledger 插件并开启自动批准（如 `--auto`）即可。显式拒绝规则仍生效。 |
| [DeepSeek Harness 0.2.2-rc.5](AGENT-ADAPTERS.md#deepseek-harnessdsh)（Web） | 客户端原生审批卡片，显示改动预览 | **无歧义**。「拒绝」或「允许一次」 | **是**，加载 Ledger 插件并开启完全权限模式即可。 |

**OpenCode 桌面兼容通过（2.4.3 本地后端源码核对，未实测桌面 UI）**：桌面与终端共用已有 Ledger 插件和审批后端，无需另写桌面钩子。桌面代码会显示改动预览；在桌面开启自动批准时，仍会按同一套权限规则放行。

## WorkBuddy

> [!IMPORTANT]
> **兼容性极差：拒绝兼容，暂不考虑继续投入适配。** WorkBuddy 不列为 Ledger 正式支持的客户端。下列内容仅记录通用 MCP 的实测能力和限制，不代表正式适配。

**记忆增删改查可用。** WorkBuddy 5.11.3 Windows 桌面端通过本地 STDIO MCP 接入 Ledger，支持按需检索，不支持首轮自动注入或轮中更正。**审批交互体验极差**：改写、删除不兼容客户端原生确认 UI。实测接入方式见 [WorkBuddy 配置](AGENT-ADAPTERS.md#workbuddy)。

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

## Claude Code

2026-12-05，Windows 上的 Claude Code 2.1.322 验收通过。Auto 自动放行了读取、改写和回读，回读结果与新值一致。改写和删除均已验证：Claude 放行后，Ledger 直接执行，审计记录为 `decided_by=host_policy`。
