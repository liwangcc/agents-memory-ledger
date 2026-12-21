# Instinct 2B 召回适配器

新装时，RTX 30 系及更新、显存 ≥4 GB 的 N 卡默认用这里的 24 层 LoRA 和 `instinct-2b-int8` 档（`install.ps1 -Full` 自动选，`-Standard` 改回 0.6B）。仓库另提供四层 LoRA。已有安装不会自动切换，重跑 `install.ps1 -Full` 或按下文手动修改。精排读取的最近候选仍为 5 条，查询上限仍为 500 字。推送门槛、指针和双跳规则保持原样。

## 使用方法

先按仓库说明启用本地 BGE-M3。另下载专用精排 `srpone/zoowork-instinct-reranker-2b` 的固定版本，保留原文件名。装有 Hugging Face CLI 时，可以在仓库根目录运行以下命令。

```powershell
hf download srpone/zoowork-instinct-reranker-2b --revision 37e8252adbae8b5c3cf41d8195a031f5d2da0398 --local-dir ./models/instinct-base
```

使用支持 BF16 的 CUDA 环境。Windows 上实测过 PyTorch 2.11.0+cu128 和 Transformers 5.8.1。两个档位共用同一份底座和适配器。启动时校验底座、索引、模型配置、分词器及适配器的 SHA-256。推理在本地完成。

备份现有 `memory.toml`，在已有段落里修改以下设置，保留其余配置。路径既可以是绝对路径，也可以相对于数据目录。请把示例里的仓库路径改成本机路径。提醒模型可选，启用时需单独保留原始 Qwen3-Reranker-0.6B 底座，版本为 `e61197ed45024b0ed8a2d74b80b4d909f1255473`。

```toml
[recall]
semantic_timeout_ms = 3000

[models.reranker]
enabled = true
profile = "instinct-2b-int8"
model = "C:/ledger/models/instinct-base"
adapter = "C:/ledger/models/instinct-2b/adapter-24l-e2.safetensors"

[models.reminder]
enabled = false
model = ""
adapter = ""
```

`models.reminder.enabled = false` 关闭所有自动保存提醒，包括决策模型、提醒适配器、语义规则库和关键词触发。自动召回和手动存取仍可用。省略此开关时提醒关闭（误提醒排查期间的临时默认）。要重新启用旧提醒模型，将开关改为 `true`，并把 `model` 和 `adapter` 分别指向 Qwen3 底座和 `models/keep-lora` 目录。

- 整个服务可用约 6 GiB 显存时，可将 `profile` 改为 `instinct-2b-bf16`，每批最多 12 对。
- 4 GiB 显卡优先尝试 `instinct-2b-int8`，每批最多 4 对。按输出通道量化权重，激活仍为 BF16。两档都把词嵌入表保留在系统内存，只计算 no 和 yes 两个输出。长输入会缩小批次。
- 4060 Laptop 压测中，500 字查询配 12 条长候选耗时 2.55 秒，示例把等待时间设为 3 秒。两版测试中最慢的一次冷启动约 104 秒。

保存后运行 `agents-memory-ledger service stop` 和 `agents-memory-ledger service start`。等启动完成，用 `agents-memory-ledger status` 检查 `judge_loaded`、`judge_profile`，以及启用提醒时的 `reminder_loaded`。再用 `agents-memory-ledger doctor` 测试。精排加载失败时仍可用向量检索，提醒加载失败时改用原有规则库。

回滚时恢复原配置并重启服务即可。标准档用 `profile = "standard"`，精排模型改回原 Qwen3 底座，适配器改回 `models/recall-lora/adapter.safetensors`，等待时间也恢复原值。无需迁移数据库。

## 权重与适用范围

[查看四层、全层、三轮训练和完整服务的对照结果](EVALUATION.zh-CN.md)

`adapter-24l-e2.safetensors` 是 24 层召回 LoRA 的第二轮权重，SHA-256 为 `3947ae4f25ac403316082b3ba9521a5969d6bf2954dc83f7c2701550b91b2fa2`。每层训练 MLP 的 gate、up 和 down 投影，共 9,437,184 个参数，学习率为 0.00005。在 4060 Laptop 上用 INT8 复核，135 道开发集正题命中 121 道，全部日常题共给出 8 条无关正文，误发 1 道空题，旧库损失为 0.018465。独立盲测已做：2026-12-16 过了留出的召回验收集 R-A1，见 [`results/recall-acceptance-20261216/README.md`](../../results/recall-acceptance-20261216/README.md)。

四层权重的 SHA-256 是 `6361115acd4a3f687d7158697afdea4ff852384edccabf0d5e998d6b7597893d`。训练第 20 到 23 层 MLP 的 gate、up 和 down 投影，LoRA 秩和 alpha 都是 16，共 1,572,864 个可训练参数。每轮 29,265 对样本，AdamW 学习率 0.0001，批量 16。适配器采用 Ledger 专用张量命名和 1 倍缩放。上游底座单独按 Apache-2.0 发布。

开发集 135 道正题中，原版命中 119 道，全部题目共给出 25 条无关正文，误发 10 道空题。四层 BF16 对应 119、12、3，INT8 对应 118、13、3。旧库损失分别为 0.023955 和 0.023680，仍高于原先的 0.022137 上限，因此保留为可选配置。尚未验证全新历史留出集和读者最终答案质量。

在 8 GiB 的 4060 Laptop 上，四层 INT8 完整服务的进程专用显存采样峰值约 3,165 MiB。物理 4 GiB 显卡、其他桌面负载和缺少原生 BF16 支持的机型仍需实测。
