# 记忆复核 LoRA：Qwen3-Reranker-0.6B

[English](README.md) | **简体中文**

`adapter.safetensors` 是训练完成后的增量权重（9,183,288 字节），不是样例或下载指针。用于判断一条记忆是否有助于回答当前消息，不是对话模型。基础模型是 [Qwen/Qwen3-Reranker-0.6B，Apache-2.0](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B/tree/e61197ed45024b0ed8a2d74b80b4d909f1255473)。本仓库不重新分发基础模型。训练只用了[公开合成库](https://github.com/liwangcc/hermes-optimization/tree/9305d5112f2b461d1a4704db269a670638a56924/memory/recall-race/finetune)。本文件夹不含训练器、用户事实或优化器状态。

## 启用（推荐：共用原版底座，无需合并）

从仓库根目录操作。使用已经装好 PyTorch、`transformers`、`safetensors`、`sentence-transformers` 和 `hf` CLI 的模型 Python 环境（**无需安装 `peft`**）。已有对应目录可跳过下载；侧车启动时会校验原版底座的 SHA-256。

```sh
hf download BAAI/bge-m3 --local-dir ./models/bge-m3
hf download Qwen/Qwen3-Reranker-0.6B --revision e61197ed45024b0ed8a2d74b80b4d909f1255473 --local-dir ./models/qwen3-base
```

然后一条命令同时开启 **BGE-M3 + 官方底座 + `recall-lora` + `keep-lora`**（Windows PowerShell）：

```powershell
$modelPython = python -c "import sys; print(sys.executable)"
agents-memory-ledger setup --no-agents `
  --semantic-python "$modelPython" `
  --embedding-model (Resolve-Path ./models/bge-m3).Path `
  --reranker-model (Resolve-Path ./models/qwen3-base).Path `
  --reranker-adapter (Resolve-Path ./models/recall-lora/adapter.safetensors).Path `
  --reminder-adapter (Resolve-Path ./models/keep-lora).Path
```

`recall-lora` 与 [`keep-lora`](../keep-lora/README.zh-CN.md) 共用同一个 0.6B 底座，底座只加载一次，连同 BGE-M3 在 Windows CUDA 上整套显存峰值约 **2.4–2.6 GiB**。如果只要召回精排，去掉 `--reminder-adapter` 即可。随后运行 `agents-memory-ledger status` 和 `agents-memory-ledger doctor`，确认 `judge_loaded: true`（保存提醒暂时默认关闭，`reminder_loaded: false` 属正常）。

## 备选：离线合并权重（`merge.py`）

如果只需要单独的合并目录做召回精排（注意：合并后的目录**不能**再与 `keep-lora` 共用底座）：

```sh
python models/recall-lora/merge.py --base ./models/qwen3-base --out ./models/qwen3-recall-ft
```

脚本在 CPU 上合并 28 层的 `q_proj`、`v_proj`（rank 16，缩放 2），校验输入且不修改底座；输出目录须不存在，另需约 1.2 GB 磁盘。随后将 `setup --reranker-model ./models/qwen3-recall-ft`（不传 `--reranker-adapter`）交给 Ledger 即可。

`--no-agents` 表示不重装客户端适配器。仅克隆仓库不会切换现有安装，更换精排权重也不会导入历史实验的重拟合系数。`276/300` 是[前身评测](../../benchmarks/README.md)的结果，不是本版保证。

## 校验（SHA-256）

- 官方底座 `model.safetensors`：`27cd75a405b9c1b46b59abfd88aaa209e6fed2a1972cde9b70e7659537c5e65b`
- 本仓库 `adapter.safetensors`：`5cbe35ca4e4d38bc4dcbdfc607f1e7b8d12d59f9b73cde74e7eef1569e12bde8`
- 发布时在 CPU 上合并的 `model.safetensors`：`6cac4d1022d65749a500a0dbabf8944581c165b59d17986c7282605c5a80d3e3`（与历史实验保存的合并权重逐字节一致）。
