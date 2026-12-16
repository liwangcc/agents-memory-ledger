# 补丁

| 补丁 | 打在哪 | 做什么 |
|---|---|---|
| `holographic-76689f9-agents-memory-ledger.patch` | [上游 Holographic 插件](https://github.com/itpartypattaya/hermes-plugin-holographic) 提交 `76689f954f500d49a7ef2eb73d0e868a5b43b53e`（0.30.1） | 生成 `engine/holographic/` 所需的改动，见下文 |
| `hermes-python-311-312-mcp.patch` | Hermes Agent 提交 [`152fe189`](https://github.com/NousResearch/hermes-agent/commit/152fe18976002e9a987422b7c6102c805d61264b)；仅适用于还没有延迟求值修复的构建 | 修复 Python 3.11/3.12 在导入 `tools/mcp_oauth.py` 时求值 `threading.Lock \| None` 失败的问题。它不补齐旧版 Hermes 的其他 MCP 功能。推荐直接使用 Python 3.14 的 MCP 构建 |
| `hermes-agent-memory-approval.patch` | Hermes Agent（日常版基线 `eccd37ae`） | `--tools plugin` 那条路要用：Hermes 批准后把确认过的参数交回工具（`approved_args`）、单次和会话批准、复查批量请求。默认的 `--tools mcp` 不需要它 |
| `hermes-turn-origin.patch` | Hermes Agent（日常版 Hermes 源码） | 可选：让 Hermes 告诉插件这一轮是不是人发的（`turn_origin`），只为人发的消息召回。默认不打，见 `docs/AGENT-ADAPTERS.md` |

## Holographic 引擎补丁

- `store.py` 在原位调整空格时保留版本和反馈，使用保存点隔离嵌套事务，在初始化失败时按统一顺序释放锁。
- `retrieval.py` 按事实库版本缓存逐条检索用的分析结果。`__init__.py` 统一重复窗口的清理，召回正文上限为 500 字符。
- `embeddings.py` 支持复用本机侧车，限制默认密钥的使用范围。HTTP 请求不携带鉴权密钥。设置页和插件说明同步更新。
- `screen.py` 修正引号识别，补充危险命令和凭证检查，缩小地址、排序字段与测试结果的误拦范围。
- 删除结果省去旧宿主提示，工具异常省去可能含私有数据的文字。

## 旧 Hermes 的 MCP 导入补丁

在兼容的 **Hermes 源码检出根目录**执行，命令中的路径改成 Ledger 检出位置：

```bash
git apply --check /path/to/agents-memory-ledger/patches/hermes-python-311-312-mcp.patch
git apply /path/to/agents-memory-ledger/patches/hermes-python-311-312-mcp.patch
```

先确认你的 Hermes 构建本身支持所需插件和 MCP elicitation。`--check` 不通过不要硬打：可能已修复或当前源码已变化。按你的 Hermes 安装方式重新加载/构建宿主，再用 `hermes mcp test agents_memory_ledger` 和新会话验证。`threading.Lock | None` 的红/绿探针使用上表固定提交的源码，在 Python 3.11 和 3.12 上复现修前错误、修后正常；这是注解兼容验证，不等于为旧宿主的所有依赖和界面作保证。

## 更新引擎

上游 Holographic 更新后：取上游新的提交，把 `holographic-76689f9-agents-memory-ledger.patch` 打上去（冲突时按上游的新代码改补丁），
再运行

```bash
python tools/sync_engine.py --holographic <打好补丁的上游检出>
```

然后跑全量测试。打补丁要在不属于别的 git 仓库的目录里做：在另一个仓库的子目录里，`git apply` 会把补丁路径算到那个仓库的
根目录，判定在当前目录之外，悄悄跳过全部改动还报告成功。
