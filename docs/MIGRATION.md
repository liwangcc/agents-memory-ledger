# 从日常版迁移

日常版是 Hermes 里的 `holographic-semantic` 插件加 Codex 里的 `hermes_shared_memory` 桥。迁移把它的事实库和设置
带进独立服务的数据目录，然后让两个 Agent 改连独立服务。

**源库全程只读。** 迁移做的是复制，原来的 `memory_store.db` 一个字节都不改，所以随时可以退回去。

## 1. 迁移事实库和设置

先把 Hermes 和 Codex 关掉，避免迁移过程中还有新写入落在旧库里。

```powershell
agents-memory-ledger migrate --from-hermes C:\Example\HermesProfile            # 从 Hermes 档案：事实库 + 插件设置
agents-memory-ledger migrate C:\Example\OldStore\memory_store.db       # 只迁一个库文件
```

也可以直接用 `agents-memory-ledger setup --from-hermes C:\Example\HermesProfile`，它在迁移之后接着登记适配器和做验证。

迁移依次做：

1. 把源库复制成 `<数据目录>\backups\memory_store.pre-standalone-<时间>.db`，旁边一份行数报告。加 `--json` 另外
   导出全部行（含事实正文，只留在本机）。
2. 把这份备份还原成 `<数据目录>\memory_store.db`。
3. 让引擎打开一次新库，完成它自己的结构升级。
4. 比对行数：`facts`、`entities`、`entity_aliases`、`fact_entities` 必须相同，`fact_versions` 不能变少。不符就
   删掉新库并报错，备份保留。
5. 写 `<数据目录>\migration-report.json`：来源、备份位置、前后各表行数、带过来的设置、回滚方法。

数据目录里已经有事实库时，`migrate` 拒绝执行。

### 设置怎么带过来

从 Hermes 档案的 `config.yaml` 里读 `plugins.hermes-memory-store` 一节，写进 `memory.toml`（数据目录里已经有
`memory.toml` 时不覆盖，只在报告里列出本来要写的项）。

| Hermes 里的设置 | `memory.toml` 里 |
|---|---|
| `semantic_enabled` | `[models.embedding] mode = "local"` 或 `"off"` |
| `semantic_url` | `[models.embedding] url` |
| `semantic_judge` | `[models.reranker] enabled` |
| `semantic_judge_model` | `[models.reranker] model` |
| `min_trust_threshold` | `[recall] min_trust` |
| `prefetch_repeat_turns` | `[recall] repeat_turns` |
| `prefetch_max_tokens` | `[recall] max_tokens` |
| `semantic_timeout_ms` | `[recall] semantic_timeout_ms`（最多 7000） |
| `catalog_enabled` 等以 `catalog_` 开头的 | 不带。事实目录在独立服务里默认关闭，要用自己在 `[engine]` 里打开 |
| 其余（`semantic_tau`、`write_gate` 等） | `[engine]` 里原样保留 |
| `db_path` | 不带，库已经换了位置 |

读取用的是一个只认「一行一个设置」的简单解析，不是完整的 YAML 解析器：值是列表或嵌套结构的设置读不了，
会列在报告的 `settings_skipped` 里（命令的输出和落盘的 `migration-report.json` 里都有），需要手工补。`scope` 不是 `profile`（按用户或按聊天分库）的档案不支持迁移。

### 迁移带不走的

- **语义侧车。** 迁移只带过来「开着语义召回」这个开关。侧车是按库文件建索引的，日常版的侧车还指着旧库：
  `doctor` 会报「侧车索引的是另一个事实库」或「没有侧车应答」，召回不会用别的库的侧车，只走词法。迁移后执行
  `agents-memory-ledger setup --semantic-python <Python> --embedding-model <模型目录>`，由服务自己为新库启动侧车并
  实测等待时间，见 [USER-GUIDE.md](USER-GUIDE.md#语义召回)。日常版侧车占着的 8791 端口要么先让出来，要么给
  新的换一个端口（`agents-memory-ledger config --set models.embedding.url http://127.0.0.1:8793`）。
- **云端向量的密钥。** 设置里只有环境变量的名字。启动服务的那个环境里要有这个变量。
- **Hermes 桌面端的记忆面板。** 设置面板、事实目录预算显示、记忆体检、阈值校准、本地模型部署是日常版插件在
  Hermes 里的功能，换成 `agents-memory-ledger` Provider 后这些项目是空的。常用设置改到 `agents-memory-ledger ui` 里做。

## 2. 让 Agent 改连独立服务

```powershell
agents-memory-ledger agents install codex          # 然后重启 Codex，在 /hooks 里信任新钩子
agents-memory-ledger agents remove bridge          # 拿掉旧的 hermes_shared_memory，否则每轮召回两次
agents-memory-ledger agents install hermes --hermes-home C:\Example\HermesProfile
# 把 <数据目录>\hermes-mcp-server.yaml 里的几行抄进 C:\Example\HermesProfile\config.yaml（记忆工具）
$env:HERMES_HOME = 'C:\Example\HermesProfile'
hermes config set memory.provider agents-memory-ledger
```

Codex 的设置文件在第一次改动前会留 `config.toml.agents-memory-ledger.bak` 和 `hooks.json.agents-memory-ledger.bak`。

带审批补丁的 Hermes 可以在同一档案上用 `agents install hermes --tools plugin` 切回插件工具，并从
`mcp_servers` 删掉 `agents_memory_ledger` 后重启。切回 MCP 工具时显式指定 `--tools mcp`，重新按该数据目录生成的
片段登记服务器。已有 `mcp_servers` 时只抄 `agents_memory_ledger` 一项，与其他服务器对齐。

## 3. 验证

```powershell
agents-memory-ledger doctor
agents-memory-ledger recall "一句以前能召回出东西的话"
agents-memory-ledger agents list                   # connected 里应当有 codex 和 hermes
```

## 回滚

**只想退回旧版（迁移之后新增的事实不要了）：**

```powershell
agents-memory-ledger agents remove codex
agents-memory-ledger agents remove hermes --hermes-home C:\Example\HermesProfile
# 去掉 C:\Example\HermesProfile\config.yaml 里 mcp_servers 下的 agents_memory_ledger 一项
$env:HERMES_HOME = 'C:\Example\HermesProfile'
hermes config set memory.provider holographic-semantic
# Codex 的两份设置用 .agents-memory-ledger.bak 换回去，旧桥就回来了
agents-memory-ledger service stop
```

旧库没有被动过，Hermes 和 Codex 回到迁移前的状态。`.agents-memory-ledger.bak` 是本工具第一次改动之前的样子：如果
之后你自己又改过 Codex 的设置，换回去会把那些改动一起丢掉，这种情况下改为手工把旧桥的两处登记加回去。

**想把迁移之后新增的事实也带回旧库：**

```powershell
agents-memory-ledger service stop
agents-memory-ledger backup "<数据目录>\memory_store.db" --out <某个目录>
agents-memory-ledger restore <上一步生成的备份> C:\Example\HermesProfile\memory_store.db
```

这会用新库的内容整体替换旧库（两边结构相同）。做之前先关掉 Hermes，并给旧库自己留一份备份。

**新库坏了，想回到迁移时的样子：**

```powershell
agents-memory-ledger service stop
agents-memory-ledger restore "<数据目录>\backups\memory_store.pre-standalone-<时间>.db" "<数据目录>\memory_store.db"
```

坏到 SQLite 已经打不开的库文件，`restore` 会先把它（连同旁边的 `-wal`、`-shm`）改名成
`memory_store.db.damaged-<时间>` 保留下来，再把备份放到原位置，输出里的 `set_aside` 是它的新名字。
