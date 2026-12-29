# 安装

Windows 是目前完整验证过的宿主平台；Ubuntu（WSL）上验证过安装、召回和终端确认，各家 Agent 本身没有在 Linux 上逐个试过。macOS 尚未在真机上验收。安装前可选择 [GitHub 源码 ZIP](https://github.com/liwangcc/agents-memory-ledger/archive/refs/heads/main.zip) 或 `git clone https://github.com/liwangcc/agents-memory-ledger.git`。

## 需要什么

- Python 3.11 或更新（[python.org](https://www.python.org/downloads/)）。
- 能访问 PyPI，用来下载依赖：`numpy`、`snowballstemmer`，以及 MCP 适配器用的 `mcp`。
- **强烈建议开启语义＋Instinct 2B 完整版**：准备一个装了 `torch`、`transformers`、`safetensors`、`sentence-transformers` 的模型 Python 环境，并下载 `BAAI/bge-m3`，RTX 30 系及更新（算力 ≥ 8.0，显存 ≥ 4 GB）的 N 卡再下固定版本 Instinct 2B 底座 `srpone/zoowork-instinct-reranker-2b`（24 层 LoRA `models/instinct-2b/adapter-24l-mlp-e2.safetensors` 已随本仓库提供，**无需安装 `peft`**）。默认的 `instinct-2b-int8` 档在 4060 Laptop 上显存峰值约 **3.1 GiB**；无 BF16 N 卡 / 纯 CPU / Apple Silicon 仅装 `bge-m3` 语义检索。不配模型也可退回纯词法，但换说法/跨语查询会漏召回且噪声明显更高。详见 [README.zh-CN.md](../README.zh-CN.md#安装推荐bge-m3--instinct-2b-int8) 与 [USER-GUIDE.md](USER-GUIDE.md#语义召回)。

## Windows

现在还没有可以 `irm … | iex` 的在线安装地址。从源码目录或一个打好的 wheel 安装：

```powershell
# 推荐：一键安装 Ledger + 模型环境 + 下载底座 + 拷贝自带 24 层 LoRA + setup 与状态验收（国内加 -HfMirror）
powershell -ExecutionPolicy Bypass -File installers\windows\install.ps1 -Full -HfMirror

# 仅安装 Ledger CLI（不下载模型，后续可手工运行 setup）
powershell -ExecutionPolicy Bypass -File installers\windows\install.ps1

# 或者指定要装的东西：wheel、源码目录，或任何 pip 认识的写法
powershell -ExecutionPolicy Bypass -File installers\windows\install.ps1 -Source C:\Downloads\agents_memory_ledger-0.1.0-py3-none-any.whl
```

安装脚本做三件事，都只在当前用户范围内：

1. 在 `%LOCALAPPDATA%\Programs\AgentsMemoryLedger\venv` 建一个独立的 Python 环境。
2. 把程序和依赖装进去。
3. 生成 `%LOCALAPPDATA%\Programs\AgentsMemoryLedger\bin\agents-memory-ledger.cmd`，并把这个 `bin` 目录加进用户的 PATH。

可选参数：`-InstallDir <目录>` 换安装位置，`-NoPath` 不改 PATH。

**升级**就是再执行一次同一条命令。装完后脚本会停掉正在运行的服务（它还带着旧程序），下一个需要它的 Agent
会用新程序把它拉起来，不用重启 Agent。脚本只停默认数据目录的服务；用 `--data-dir` 另起的要自己停：
`agents-memory-ledger service stop --data-dir <目录>`。

0.6B 精排（`profile = "standard"`）和保存提醒 2026-12-22 退役。旧配置照常能加载：原来开着 0.6B 精排的先不带精排运行，
`doctor` 和服务日志会说明；显卡是 RTX 30 系及更新、显存 ≥4 GB 的，用 `-Full` 升级就换成 Instinct 2B。

装完**新开一个终端**，然后：

```powershell
# 推荐（RTX 30 系及更新，显存 ≥4 GB）：一条命令开启完整语义＋Instinct 2B INT8 召回精排
agents-memory-ledger setup `
  --semantic-python C:\Example\ModelEnv\Scripts\python.exe `
  --embedding-model C:\Example\Models\bge-m3 `
  --reranker-profile instinct-2b-int8 `
  --reranker-model C:\Example\Models\instinct-base `
  --reranker-adapter .\models\instinct-2b\adapter-24l-mlp-e2.safetensors

# 无 BF16 CUDA 显卡（老 N 卡 / 纯 CPU / Apple Silicon）：只开 BGE-M3 语义检索，不开精排
agents-memory-ledger setup --semantic-python C:\Example\ModelEnv\Scripts\python.exe --embedding-model C:\Example\Models\bge-m3

# 降级：无模型纯词法（不推荐日常主力）
agents-memory-ledger setup

# 从现有 Hermes 档案迁移事实库和设置（可与上面语义参数一起传）
agents-memory-ledger setup --from-hermes C:\Example\HermesProfile

# 验收：确认 semantic.enabled=true、state=ready、judge_loaded=true、judge_profile=instinct-2b-int8
agents-memory-ledger status
agents-memory-ledger doctor
agents-memory-ledger recall "一句你会对 Agent 说的话"
```

`setup` 依次做这些事，并把每一步的结果打印出来：

1. 建数据目录和 `memory.toml`（默认 `%LOCALAPPDATA%\AgentsMemoryLedger`，用 `--data-dir` 换）。
2. 新建事实库；带 `--from-hermes <档案>` 或 `--migrate <库文件>` 时改为迁移，见 [MIGRATION.md](MIGRATION.md)。
3. 检测显卡，只报告。不下载模型。带 `--semantic-python <Python>` 和 `--embedding-model <模型目录>`
   （可再加 `--reranker-model <目录>`）时开启语义召回：写好配置，等侧车加载完，报告设备，实测查找和精排
   要多久，并把召回的等待时间调到够用；连上限都等不及、或测不了的那一项会被关掉并说明。侧车没起来或
   还没法实测时退出码是 4，其余步骤照常完成。输出怎么读见
   [USER-GUIDE.md](USER-GUIDE.md#开启)。不带这些参数时，输出的 `next` 里会给出这条命令。
4. 发现本机的 Codex、Hermes、OpenCode、DeepSeek Harness、ZCode、Claude Code 配置并安装相应适配器（[各端说明](AGENT-ADAPTERS.md)）。不想登记加 `--no-agents`。
5. 启动服务，存一条探针事实、召回它、再清除，证明读写和召回是通的。清除后库里会留一行墓碑记录（一个哈希，
   没有正文）。不想写入加 `--no-write-test`。开语义召回时，实测就在探针还在库里的时候做：空库里精排
   才有东西可读。
6. 跑一遍 `doctor`，列出接下来要手工做的事。

`setup` **不会**改 Hermes 的 `config.yaml`，也不会删除旧的 `hermes_shared_memory`。Hermes 那边有两处要你自己
动手，`setup` 的输出里都写着：把 `<数据目录>\hermes-mcp-server.yaml` 里的几行抄进 Hermes 的 `config.yaml`
（记忆工具）。已有 `mcp_servers` 时只抄 `agents_memory_ledger` 一项，与其他服务器对齐。将 `HERMES_HOME` 设为这次
安装选择的档案，再运行 `hermes config set memory.provider agents-memory-ledger`（召回）。两种工具来源的区别见
[AGENT-ADAPTERS.md](AGENT-ADAPTERS.md#hermes)。

## 卸载

```powershell
agents-memory-ledger agents remove codex
agents-memory-ledger agents remove hermes        # 然后把 Hermes 的 memory.provider 改回原值，去掉 config.yaml 里 mcp_servers 的 agents_memory_ledger 一项
powershell -ExecutionPolicy Bypass -File installers\windows\install.ps1 -Uninstall
```

卸载脚本会停掉服务、删除安装目录、把 PATH 里的那一项去掉。**数据目录不动**，事实库还在。

## macOS 和 Linux

```bash
curl -fsSL https://raw.githubusercontent.com/liwangcc/agents-memory-ledger/main/install.sh | bash
# 要带参数时：… | bash -s -- --hf-mirror
```

在克隆下来的仓库里就是 `bash install.sh`。`--check` 只看不装：说出这台机器能用哪一档、要多少磁盘、缺什么。其余参数见 `--help`。

- 程序和模型都在 `~/.local/share/agents-memory-ledger-app`（`--dir` 换地方），命令链到 `~/.local/bin/agents-memory-ledger`。不要 root，不改 shell 的配置文件；这个目录不在 PATH 里时会告诉你加哪一行。
- 要 Python 3.11 或更新，并且带 `venv`。没有的话装 [uv](https://docs.astral.sh/uv/) 也行，脚本会用它带来的 Python。缺的时候退出码是 3，并打印该跑哪条命令。
- N 卡算力 ≥ 8.0、显存 ≥ 4 GB 的带上 Instinct 2B 精排，否则只装 BGE-M3：更老的 N 卡在显卡上跑，没有 N 卡的在 CPU 上跑（Apple 芯片也是）。Intel 芯片的 Mac 没有新版 PyTorch，只能按词召回。
- 中断了就原样再跑一次，下好的不会重下。升级也是再跑一次。`--uninstall` 卸掉程序和模型，事实库不动。

只要程序、不要模型：`bash install.sh --cli-only`。

2026-12-24 在 Ubuntu 24.04（WSL）上用这个脚本实际装过：没有显卡的一档 4 分半（3.8 GB），RTX 3080 上带 Instinct 2B 的一档 7 分钟（只换 PyTorch，2B 底座用的是先前下好的）。
下载中断再续、两档互换、只升级程序、卸载都试过；用编的事实走过存、召回、压缩以后再给、每周整理、终端确认。macOS 没有在真机上装过，
由 GitHub 的 macOS 机器在脚本改动时自动装一遍（`.github/workflows/install.yml`）。

数据目录默认是 macOS 的 `~/Library/Application Support/AgentsMemoryLedger`、Linux 的 `~/.local/share/agents-memory-ledger`。
已知的平台差别：Agent 的 MCP 客户端不支持询问时，需要批准的写入在 Windows 上弹本地对话框，在这两个系统上留给你在终端里用
`agents-memory-ledger approve` 确认。

## 从源码运行（开发用）

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
.venv/Scripts/python -m pytest -q
```
