# Instinct 2B 召回适配器

新装时，RTX 30 系及更新、支持原生 BF16 且显存 ≥4 GB 的 N 卡默认使用本目录的 24 层 LoRA（`adapter-24l-e2.safetensors`）和 `instinct-2b-int8` 档（`install.ps1 -Full` 自动选择）。

> **已下架配置：** 旧版 4 层适配器（`adapter.safetensors`）、Qwen3-Reranker-0.6B `standard` 档（`models/recall-lora`）以及保存提醒体系（`models/keep-lora`、`models.reminder`、`models.decision`）已从仓库移除。

## 安装与启用

先按仓库说明启用本地 BGE-M3，再下载固定版本的 `srpone/zoowork-instinct-reranker-2b`（保留原文件名）：

```powershell
hf download srpone/zoowork-instinct-reranker-2b --revision 37e8252adbae8b5c3cf41d8195a031f5d2da0398 --local-dir ./models/instinct-base
```

需要支持原生 BF16 的 CUDA 环境（Windows 上实测过 PyTorch 2.11.0+cu128 和 Transformers 5.8.1）。`instinct-2b-int8` 和 `instinct-2b-bf16` 共用同一份底座和 `adapter-24l-e2.safetensors`。启动时与加载并行校验底座权重、索引、配置、分词器和适配器 SHA-256，全程离线推理。

在 `memory.toml` 中配置（路径可用绝对路径或相对数据目录的路径）：

```toml
[recall]
semantic_timeout_ms = 3000
# 可选：开启主动搜索宽池（临时关闭适配器，用 2B 底座排序）
explicit_wide = false

[models.reranker]
enabled = true
profile = "instinct-2b-int8"
model = "C:/ledger/models/instinct-base"
adapter = "C:/ledger/models/instinct-2b/adapter-24l-e2.safetensors"
# 可选：explicit_wide = true 时用 hs-rerank-1 先筛一轮再交给 2B 底座
wide_hs = ""
```

### `instinct-2b-int8` 与 `instinct-2b-bf16` 怎么选

- **`instinct-2b-int8`（默认）：** 面向 4–8 GB N 卡（4060 Laptop 实测显存峰值约 3.1 GiB）。按输出通道 INT8 量化底座权重、激活与 LoRA 保持 BF16，每批最多 4 对。已标定 **0.10** 推送门槛，并启用**长消息拆句召回**（最多 32 句，含纯逗号长句切段，挑最接近的 5 对精排，门槛 0.40；相邻两句连成一段，读最接近的 3 条事实，门槛 0.50，旁边已有别的事实时 0.90）。
- **`instinct-2b-bf16`：** 适合服务可用显存 ≥6 GiB 的显卡（如 3080/4080/4090），每批最多 12 对，吞吐更高。当前推送门槛维持 0.20（长消息拆句目前仅对已实测的 `instinct-2b-int8` + `adapter-24l-e2` 启用）。

两档均将词嵌入表常驻系统内存，只计算 `no` 和 `yes` 两个输出 logit。

改完后执行 `agents-memory-ledger service stop` 和 `agents-memory-ledger service start`，等待冷启动完成（启动优化后 Windows 实测约 17 秒），再用 `agents-memory-ledger status` 检查 `judge_loaded: true` 与 `judge_profile`，并用 `agents-memory-ledger doctor` 核验。

## 权重来源与实测

[查看四层、全层、三轮训练和完整服务的对照结果](EVALUATION.zh-CN.md)

- `adapter-24l-e2.safetensors` 是 24 层召回 LoRA 的第二轮权重（SHA-256：`3947ae4f25ac403316082b3ba9521a5969d6bf2954dc83f7c2701550b91b2fa2`），覆盖全部 24 层 MLP 的 `gate_proj`、`up_proj`、`down_proj`（`r=16`、`alpha=16`，共 9,437,184 参数，`lr=5e-5`）。
- 通过独立盲测验收集 R-A1（[结果](../../results/recall-acceptance-20261216/README.md)），并在 R-A2 上确定 INT8 推送门槛为 `0.10`（[结果](../../results/recall-acceptance-20261217/README.md)）。
- 长消息拆句召回与纯逗号长句切段在未见分组上通过验收（[结果](../../training/runs/prompt-noise-20261221/README.md)）。
- 宽池主动搜索（`explicit_wide = true`，裸 2B 底座或 `hs-rerank-1` 预筛）在 LoCoMo 与 LongMemEval 上完成实测（[结果](../../results/sidecar-20261220/README.md)）。
