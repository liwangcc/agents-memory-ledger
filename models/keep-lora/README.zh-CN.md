# 提醒 LoRA：Qwen3-Reranker-0.6B

[English](README.md) | **简体中文**

`adapter_model.safetensors` 是训练完成的增量权重（9,189,904 字节），和 `adapter_config.json` 一起是一个标准的 PEFT 目录。它判断用户的一句话是不是说了「以后的会话里还用得上的事」（偏好、规矩、决定、更正、关于用户和项目的事实、搁置的事）。Ledger 只拿这个判断来决定要不要提醒正在工作的模型「这句可能该存」，存不存仍由那个模型决定。它不是对话模型。

基础模型是 [Qwen/Qwen3-Reranker-0.6B，Apache-2.0](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B/tree/e61197ed45024b0ed8a2d74b80b4d909f1255473)，本仓库不重新分发。训练只用了仓库里的合成句子（`training/keeping/`），配方和验收规格见 [docs/TRAINING.md](../../docs/TRAINING.md)，这一份对应的训练记录是 `training/runs/keep-q3r-0.6b-20261209-5`。

## 量过的效果

2026-12-09，在没用来调过任何东西的 100 条消息上（该存的和普通的各 50 条），概率到 0.5 就提醒：

| | 提醒到的（共 50 条该存） | 误提醒（共 50 条普通） |
|---|---:|---:|
| 这个 adapter | 50 | 3 |
| Ledger 自带的对照库加词表 | 29 | 14 |

历次结果在 [docs/TRAINING-RESULTS.md](../../docs/TRAINING-RESULTS.md)。它只在 CUDA 上用：一条消息在笔记本 GPU 上约 50 毫秒，在 CPU 上要 0.9 到 2.4 秒。

## 启用

它和召回的 LoRA（[`models/recall-lora`](../recall-lora/README.zh-CN.md)）挂在同一个底座上，底座只加载一次。所以精排要改成「官方原版底座加 adapter」，不能用 `merge.py` 合并出来的目录。

已有下述版本的官方底座就跳过下载：

```sh
hf download Qwen/Qwen3-Reranker-0.6B --revision e61197ed45024b0ed8a2d74b80b4d909f1255473 --local-dir ./models/qwen3-base
```

如果是**全新安装**，可以在仓库根目录用一条命令同时开启 BGE-M3 + 官方底座 + `recall-lora` + `keep-lora`：

```powershell
$modelPython = python -c "import sys; print(sys.executable)"
agents-memory-ledger setup `
  --semantic-python "$modelPython" `
  --embedding-model (Resolve-Path ./models/bge-m3).Path `
  --reranker-model (Resolve-Path ./models/qwen3-base).Path `
  --reranker-adapter (Resolve-Path ./models/recall-lora/adapter.safetensors).Path `
  --reminder-adapter (Resolve-Path ./models/keep-lora).Path
```

保存提醒 2026-12-17 起默认关闭。上面的 `setup` 只写入 adapter 的路径，还要执行 `agents-memory-ledger config --set models.reminder.enabled true` 才会提醒。

在已经开了语义召回的安装上，从仓库根目录执行（Windows PowerShell）：

```powershell
agents-memory-ledger config `
  --set models.reranker.enabled true `
  --set models.reranker.model (Resolve-Path ./models/qwen3-base).Path `
  --set models.reranker.adapter (Resolve-Path ./models/recall-lora/adapter.safetensors).Path `
  --set models.reminder.adapter (Resolve-Path ./models/keep-lora).Path `
  --set models.reminder.enabled true
agents-memory-ledger service stop
agents-memory-ledger doctor
```

`service stop` 之后，下一个客户端会让服务带着新配置重新启动侧车。侧车的 Python 环境只需要 PyTorch、`transformers` 和 `safetensors`，不需要安装 PEFT。侧车启动时校验底座的 SHA-256，对不上就不加载精排；没有 CUDA 时不加载这个 adapter，提醒照旧由对照库决定。`doctor` 会说侧车有没有带上它。

## 校验（SHA-256）

- 官方底座 `model.safetensors`：`27cd75a405b9c1b46b59abfd88aaa209e6fed2a1972cde9b70e7659537c5e65b`
- 本目录 `adapter_model.safetensors`：`2f1e044da58070ccf9df9f712c6e639eab399863a205171e77198ead15ea7db6`
