# Agents’ Memory Ledger

[English](README.md) | **简体中文**

**开新对话，不必从头交代项目；换个 Agent，也不用再交代一遍。** Ledger 把你决定保留的项目规则、偏好和更正存在本机。接好适配器后，新消息到来时先查相关记忆，再把命中的内容交给模型，不需要每轮塞入整本笔记。

[开始安装](#下载安装和接入) · [看我的客户端能用什么](#客户端兼容表) · [下载微调权重](models/recall-lora/README.zh-CN.md) · [下载源码 ZIP](https://github.com/liwangcc/agents-memory-ledger/archive/refs/heads/main.zip)

| 你的用法 | Ledger 帮你省下什么 |
|---|---|
| **只用一个 Agent，常开新对话** | 比如让 Claude Code 记住「这个项目的回归测试要用独立数据库」。下次开新会话讨论怎么跑测试，它能在回答前找回这条规则。以后规则变了，可以改写同一条事实，有版本历史可查。 |
| **在多个 Agent 或窗口之间切换** | 比如 Codex 已经读到「周五交付」，你在 Hermes 里把同一条事实改成「周四」。两端连的是同一本机账本，Codex 可以在下次工具返回时收到更正；它若拿旧版本回写，也不会覆盖新日期。 |

**想多找回有用的，又少看无关的？** 默认按词检索，不需要显卡或模型下载；也可以用 BGE-M3 按意思找候选，再用针对记忆任务微调的 Qwen3 精排。前身在同一套合成题上，对比带相同关键词的 Holographic 原版，LoRA＋重拟合配置让前五条命中目标的题数从 **244/300 增至 276/300**，同时展示的非目标事实从 **1,004 条降至 365 条**。[查看逐项对照与评测限制](#召回对照与微调)。这是前身的检索实验，不是当前默认安装的回答正确率。

Windows 已有 **Claude Code、Codex、Hermes、OpenCode、DeepSeek Harness、ZCode** 六种正式接入；WorkBuddy 仅支持按需调用 MCP，没有自动召回或轮中更正。[逐端能力与条件](#客户端兼容表)

## 能做什么

| 能力 | 实际行为 |
|---|---|
| **跨 Agent 共享** | 各客户端连接同一个本地服务，不用复制各自的数据库。只登记通用 MCP 不会自动加载召回和更正钩子。 |
| **防双写与并发覆盖** | 同一个数据目录只起一个服务；重复正文可去重。同一事实的多方改写必须带读到的 `expect` 版本，版本不符即拒绝；审批后执行前再验一次，避免后提交的旧文本覆盖别人刚写的新事实。它不保证把两条语义相近但文字不同的事实自动合并。 |
| **防继续使用过期记忆** | 记录近期召回或读到的事实版本。对受跟踪的事实，宿主在工具返回或下一轮边界收到更正；旧版写入仍会被拒绝。不会中断已经发出的模型请求，也不检查没有经过账本的普通工具动作。 |
| **召回边界** | 对新对话消息预取，跳过寒暄、已识别的后台消息和同轮重复输入；默认允许无法验证来源的宿主事件，严格模式可拒绝 `unverified`，但会影响没有来源标记的宿主自动召回。也能用 `recall` 主动读。 |
| **审批与历史** | 改写/删除等操作需确认，拒绝、超时或审批后事实已变则不执行。能传递自动批准的宿主可免问；是否显示差异、用客户端表单还是 Windows 本地弹窗，见 [交互体验兼容性一览](docs/INTERACTION-COMPATIBILITY.md)。 |
| **本地 UI** | `agents-memory-ledger ui` 查看服务、数据、连接中的 Agent、召回和配置诊断。只监听回环地址，定位为单机、单用户，不要对公网开放端口。 |

## 客户端兼容表

以下为 **Windows 已验证的接入路径**。「自动召回」指消息送入模型前注入记忆；「轮中更正」指随后有工具返回时，将已召回事实的新版本交给当前会话，而不是打断正在执行的模型请求。

| 客户端 | 接入方式 | 按需读写／检索 | 自动召回 | 轮中更正 | 改写／删除确认及免问条件 |
|---|---|---|---|---|---|
| [Codex](docs/AGENT-ADAPTERS.md#codex) | MCP + Ledger 钩子 | 支持 | 实测 | 实测 | 客户端「接受／拒绝」；安装并信任 `PreToolUse` 钩子后，完全访问可免问 |
| [Hermes](docs/AGENT-ADAPTERS.md#hermes) | Provider 插件 + 默认 MCP | 支持 | 实测 | 实测 | 客户端「是／否」；Provider 插件识别到全自动时免问 |
| [OpenCode 2.4.3（终端）](docs/AGENT-ADAPTERS.md#opencode) | OpenCode 插件 | 支持 | 实测 | 实测 | 客户端权限提示，终端不显示改动预览；`--auto` 可免问，显式拒绝规则仍生效 |
| [DeepSeek Harness 0.2.2-rc.5（Web）](docs/AGENT-ADAPTERS.md#deepseek-harnessdsh) | Cordis 插件 + MCP | 支持 | 实测 | 实测 | 客户端审批卡，带改动预览；完全权限可免问 |
| [ZCode CLI](docs/AGENT-ADAPTERS.md#zcode) | 手工登记 MCP + Ledger 进程钩子 | 支持 | 实测 | 实测 | 普通模式选 **Yes** 并提交；启用并信任权限钩子后，自主模式和完全访问直接放行事实改写、删除 |
| [Claude Code 2.1.322](docs/AGENT-ADAPTERS.md#claude-code) | Ledger 进程钩子＋可选手工登记 MCP | 读取、改写和删除实测通过 | 实测 | 实测 | Auto 模式验收通过，Ledger 沿用 Claude 对本次改写或删除的授权 |
| [WorkBuddy 5.11.3（桌面）](docs/INTERACTION-COMPATIBILITY.md#workbuddy) | **仅通用 MCP，不继续适配** | 支持 | 不支持 | 不支持 | 不兼容客户端确认；仅 Windows 本地弹窗，完全访问仍需确认 |

- **OpenCode Desktop 2.4.3**：源码确认与终端共用同一后端和插件，无需额外钩子；未实测桌面 UI。**ZCode** 的自动召回和轮中更正实测用的是 CLI，不是桌面 UI；**DeepSeek Harness** 的子代理未实测。
- 免问不等于跳过版本校验。表单差异、回退行为和各端验收范围见[交互体验兼容性详情](docs/INTERACTION-COMPATIBILITY.md)。

## 召回对照与微调

共享事实库之外，还做了**语义候选、本地交叉编码器精挑和复核模型 LoRA 微调**。下面把前身实验与当前 Ledger 的测量分开；命中指检索结果含目标事实，不等于模型最终回答正确。

**前身对 Holographic 原版的同题对照。** 固定同一批 618 行，其中 300 道有目标；原版是当时的 v0.31.4，比较时带同一套关键词。以下只数展示全文，未展示的指针另计。

| 前身实验臂 | 命中@5 | 展示全文 | 其中非目标 | 噪声行 | 混淆行 |
|---|---:|---:|---:|---:|---:|
| Holographic 原版，不带关键词 | 206 / 300 | 1139 | 915 | 142 | 45 |
| Holographic 原版，带关键词（公平基线） | 244 / 300 | 1273 | 1004 | 155 | 52 |
| 前身日常版，Qwen3-Reranker-0.6B 复核 | 273 / 300 | 822 | 524 | 129 | 31 |
| 前身日常版，LoRA + 重拟合系数 | **276 / 300** | **673** | **365** | **122** | **31** |

相对**带关键词**的原版，日常版多命中 29 题，LoRA 配置多命中 32 题（+13.1%）；关键词本身带来的 38 题不算这些优化的增益。原版两臂可用公开逐题行复算；日常版两臂是冻结历史回执，完整 harness 未公开。[对照方法、复算入口与逐格原始输出](benchmarks/README.md#同题对照前身-vs-holographic历史-618-行)来自 [`hermes-optimization`](https://github.com/liwangcc/hermes-optimization)。

### 微调过的 Qwen3-Reranker-0.6B

不是只接一个现成模型：在原版权重上训练了 `q_proj` / `v_proj` 的 LoRA，只替换复核打分器。**30 个自写合成库，27 个训练（23,328 对），3 个留出（2,592 对）**，官方题集不参与 LoRA 训练。留出库 AUC **0.9919 → 0.9976**；上述 618 行中，复核模型微调前后命中 **273 → 276**，非目标 **524 → 365**。

这组 LoRA 结果另用开发池重拟合了三个系数，不能把全部差异只归因于权重；沿用原系数的另一臂是 **272 / 300**、非目标 **263**。[训练方法、合成数据、留出分数和两种配置](benchmarks/README.md#qwen3-复核器的-lora-实验)均公开。仍丢 1 个原版能命中的目标，没有通过「一个目标都不丢」的门禁；这些是合成题上的前身历史结果，**不是当前 Ledger 的新测成绩**。

**[微调权重及启用方法](models/recall-lora/README.zh-CN.md)已随仓库分发，可选，不改变默认安装。** 权重是约 9 MB 的 LoRA 增量；用附带脚本与官方底座合并，将输出目录传给 `--reranker-model` 即可。默认仍是无需下载模型的词法召回。当前 Ledger 另有 8 条虚构事实、12 个查询的独立服务冒烟测量，详见[完整评测说明](benchmarks/README.md)。

## 下载、安装和接入

安装 **Ledger 服务**需要 Python 3.11+。Windows PowerShell：

```powershell
git clone https://github.com/liwangcc/agents-memory-ledger.git
cd agents-memory-ledger
powershell -ExecutionPolicy Bypass -File installers/windows/install.ps1
```

新开终端，再执行：

```powershell
agents-memory-ledger setup --no-agents
agents-memory-ledger agents install    # 为检测到的客户端安装适配器，剩余配置见 next
agents-memory-ledger doctor
agents-memory-ledger ui
```

`agents install` 按各自的设置目录识别 Agent，能写的直接写好；要改 Agent 自己文件的（Hermes 的 `config.yaml`、dsh 的
`cordis.patch.yml`）和重启、信任钩子这类，列在每个 Agent 的 `next` 里，可以交给你的 Agent 照着做。也能点名只装一个，
例如 `agents install codex`。ZCode 默认装在用户级配置 `~/.zcode/cli/config.json`，要装进某个工作区时点名并给
`--zcode-config`。

1. **Codex：**重启，输入 `/hooks` 并信任这套钩子。已经有旧的记忆 MCP、提交前钩子或另一个共享记忆服务时，先备份配置，再停用旧接入，避免同一轮注入两次或把两份库当成一份。
2. **Hermes：**把安装输出指向的 `hermes-mcp-server.yaml` 中 `agents_memory_ledger` 项合并到目标档案 `config.yaml` 的 `mcp_servers`，不要覆盖别的服务器；然后针对同一档案运行 `hermes config set memory.provider agents-memory-ledger`，重启相关宿主。只启用一套记忆工具。详见 [Agent 接入](docs/AGENT-ADAPTERS.md#hermes)。
3. **OpenCode 2：**`agents-memory-ledger agents install opencode`，插件自己登记 MCP，不改 `opencode.json`。详见 [OpenCode 接入](docs/AGENT-ADAPTERS.md#opencode)。
4. **DeepSeek Harness：**`agents-memory-ledger agents install dsh`，把数据目录里 `dsh-cordis-patch.yml` 的几行粘进 dsh 的 `cordis.patch.yml`，重启 dsh。详见 [DeepSeek Harness 接入](docs/AGENT-ADAPTERS.md#deepseek-harnessdsh)。
5. **ZCode：**按[其他 MCP Agent](docs/AGENT-ADAPTERS.md#其他-mcp-agent)登记 MCP 工具（`--agent zcode`），再 `agents-memory-ledger agents install zcode` 安装提交前召回、Ledger 调用前权限上报和工具后更正钩子。详见 [ZCode 接入](docs/AGENT-ADAPTERS.md#zcode)。

6. **Claude Code：**`agents-memory-ledger agents install claude-code`，重启后即可使用回答前召回和工具后更正。需要主动存取事实时，按安装输出 `next` 登记 MCP。[Claude Code 接入](docs/AGENT-ADAPTERS.md#claude-code)
7. **关掉各 Agent 自带的记忆：**同时开着自带记忆和 Ledger，模型会把事实分开存在两处、各存一半。Hermes 先把 `MEMORY.md`、`USER.md` 的内容存进 Ledger，再对同一档案执行 `hermes config set memory.memory_enabled false` 和 `hermes config set memory.user_profile_enabled false`；Codex 在 `config.toml` 的 `[features]` 下写 `memories = false`；Claude Code 在 `/memory` 里关掉 auto memory，或在 `settings.json` 写 `"autoMemoryEnabled": false`；其他 Agent 有自带的记忆也照样关掉。Codex、Hermes 的还开着时，`agents install` 输出的 `own_memory` 和 `doctor` 会提示。[各家关法](docs/USER-GUIDE.md#只留一套记忆)

**试一下，不需要第二个 Agent。** 在已接好记忆工具的客户端里说：「请把这条存进 Ledger：灰桦学习小组用蓝色便签记单词。」确认保存后，开一个空白对话，只问「灰桦学习小组用什么颜色的便签？」不要在问题里带答案。想试跨 Agent，就把同一个问题发给接入同一库的另一个客户端。纯 MCP 接入需主动调用 `recall`；若没召回，可以用 `agents-memory-ledger agents list` 和 `agents-memory-ledger doctor` 检查接入状态。

在已有 Python 虚拟环境中，也可用 `python -m pip install ".[mcp]"` 从克隆/ZIP 安装。**没有 PyPI 发行**；Linux/WSL、迁移旧库与回滚见 [安装](docs/INSTALL.md) 和 [迁移](docs/MIGRATION.md)。

![从独立测试库运行的本地 UI](docs/images/ledger-ui.png)

### Hermes 宿主的 Python 版本

| Hermes 的解释器 | 默认 MCP 路线 |
|---|---|
| **3.14** | 已验收支持 MCP elicitation 的构建，无需打审批补丁，推荐。未来 Python 版本仍需 Hermes 本身支持，不承诺未发布版本。 |
| **3.13** | `threading.Lock` 已是类，不应触发下述注解问题；本项目未做该版本 Hermes 全链路验收。 |
| **3.11 / 3.12** | 受影响旧构建会在加载 `tools/mcp_oauth.py` 时因 `threading.Lock \| None` 跳过工具发现。升级 Hermes 的 Python，或对匹配的源码基线应用 [3.11/3.12 兼容补丁](patches/README.md)。注解补丁不同于 `--tools plugin` 路线的审批补丁。 |

### CPU、CUDA、MPS 与模型

- **没有显卡也能用**：默认词法召回，不需要下载模型、不依赖 Torch。可选本地侧车在词法结果上做 **BGE-M3** 向量补充，再用 **Qwen3-Reranker-0.6B** 复核/排序。侧车没就绪、失联或超时会降级，不把部分结果说成完整语义召回。
- **CUDA**：侧车在可用时自动选择 CUDA。**CPU-only** 可跑语义模型，但通常更慢。**Apple MPS**：用 `SEMANTIC_DEVICE=mps` 显式启用，现有侧车代码有这一路；前身在一台 M5 有实测，Ledger 本身还未完成 macOS/MPS 全链路验收。
- **耗时、资源和召回精度**：首页给出前身与 Holographic 的同题对照，[完整评测](benchmarks/README.md)另列当前 Ledger 的服务测量和复算边界，不混用数字。
- **模型微调**：[LoRA 方法与结果](#微调过的-qwen3-reranker-06b)见上；接入自己的兼容模型目录见[语义召回](docs/USER-GUIDE.md#语义召回)。

## 路线图

未来考虑支持 **跨设备的常驻 MCP 服务**：通过稳定的 HTTPS 地址和 Token 鉴权接入同一份事实账本。[路线图](docs/ROADMAP.md)说明与现有本地模式的区别，以及多人共享前所需的身份和分区保护。**尚未实现；当前仅支持本机接入。**

## 文档与测试

- [日常用法与设置](docs/USER-GUIDE.md) · [Agent 和 MCP 接入](docs/AGENT-ADAPTERS.md) · [排查](docs/TROUBLESHOOTING.md) · [每周记忆巡检](docs/MEMORY-AUDIT.md) · [架构与 HTTP 接口](docs/ARCHITECTURE.md)
- `python -m pip install -e ".[dev]"` 后运行 `python -m pytest -q`。测试使用虚构事实和临时库，不需要日常数据库、模型权重或账号凭据。
- [合成学习场景](benchmarks/synthetic.json) · [跨引擎回放夹具](tests/parity/hermes_transcript.json) · [第三方归属](NOTICE)
