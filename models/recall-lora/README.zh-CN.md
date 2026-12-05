# 记忆复核 LoRA：Qwen3-Reranker-0.6B

[English](README.md) | **简体中文**

`adapter.safetensors` 是训练完成后的增量权重（9,183,288 字节），不是样例或下载指针。用于判断一条记忆是否有助于回答当前消息，不是对话模型。基础模型是 [Qwen/Qwen3-Reranker-0.6B，Apache-2.0](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B/tree/e61197ed45024b0ed8a2d74b80b4d909f1255473)。本仓库不重新分发基础模型。训练只用了[公开合成库](https://github.com/liwangcc/hermes-optimization/tree/9305d5112f2b461d1a4704db269a670638a56924/memory/recall-race/finetune)。本文件夹不含训练器、用户事实或优化器状态。

## 启用

从仓库根目录操作。使用已经装好 PyTorch、`safetensors` 和 `hf` CLI 的模型 Python 环境。已有下述版本官方底座时跳过第一步，把 `--base` 指向现有目录。

```sh
hf download Qwen/Qwen3-Reranker-0.6B --revision e61197ed45024b0ed8a2d74b80b4d909f1255473 --local-dir ./models/qwen3-base
python models/recall-lora/merge.py --base ./models/qwen3-base --out ./models/qwen3-recall-ft
```

第二步在 CPU 上合并 28 层的 `q_proj`、`v_proj`（rank 16，缩放 2），校验输入，不修改底座；输出目录须不存在，并另需约 1.2 GB 磁盘。不是 PEFT 的 `from_pretrained` 目录，不要直接把 `adapter.safetensors` 传给 Ledger。

接着按[语义召回安装说明](../../docs/USER-GUIDE.md)准备 BGE-M3 和模型 Python，再把 `setup` 的 `--reranker-model` 指向**合并后目录**：

```sh
agents-memory-ledger setup --no-agents --semantic-python <模型环境的Python路径> --embedding-model <BGE-M3目录> --reranker-model ./models/qwen3-recall-ft
```

`--no-agents` 表示不重装客户端适配器。查看 `setup` 输出确认精排已启用。仅克隆仓库不会切换现有安装，更换精排权重也不会导入历史实验的重拟合系数。`276/300` 是[前身评测](../../benchmarks/README.md)的结果，不是本版保证。

## 校验（SHA-256）

- 官方底座 `model.safetensors`：`27cd75a405b9c1b46b59abfd88aaa209e6fed2a1972cde9b70e7659537c5e65b`
- 本仓库 `adapter.safetensors`：`5cbe35ca4e4d38bc4dcbdfc607f1e7b8d12d59f9b73cde74e7eef1569e12bde8`
- 发布时在 CPU 上合并的 `model.safetensors`：`6cac4d1022d65749a500a0dbabf8944581c165b59d17986c7282605c5a80d3e3`（与历史实验保存的合并权重逐字节一致）。
