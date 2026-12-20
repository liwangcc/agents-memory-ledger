# 2026-12-13 召回 LoRA 训练交接

用户计划在 2026-12-13 唤醒任一 agent 后，用自己的 RTX 3080 训练。2026-12-12 只备料和验证。没有定时启动、远端变更或上线授权。训练完成后按末节清理临时记忆。

## 开始前

1. 从当前仓库根目录工作。读取本文件和 [复核清单](reviewed/audit.json)。使用 `benchmarks/results/task-v2/ledger-3080-reviewed.zip`，SHA-256 为 `2d9800c4436b981c7c264debb5113acc2735ea318793a2a9719a7ee41637868b`。旧版 `ledger-3080.zip` 和 `frozen/` 仅供追溯，含已发现的错标，不用于训练。压缩包为本机归档，不进 Git。缺包时在本机运行 `python training/recall/task-v2/launch.py pack`，需相邻的 `../hermes-optimization/memory/recall-race`。重新打包后按新包校验传输两端，ZIP 时间戳可以不同。
2. 3080 的接入记录见共享记忆 #430。先确认主机可达、GPU 空闲、WSL 中的训练环境和原始模型路径。用已配置的 `my-pc` 向该主机传训练包，解压到 WSL 的 `~/ledger-training/remote-3080` 下全新子目录。不要带真实记忆、密钥、验收集或整个工作区。压缩包只含训练所需代码、合成库、冻结数据、原召回 LoRA 和历史一致性记录。已在本机另解目录通过 WSL 分词校验，未实测远端。
3. 原始底座为 `Qwen/Qwen3-Reranker-0.6B`，revision 为 `e61197ed45024b0ed8a2d74b80b4d909f1255473`。优先使用对方机器已验证的 venv 和底座。缺底座时从本机 `../hermes-optimization/vendor/models/qwen3-reranker-0.6b` 补齐。2026-12-12 预检环境为 torch 2.15.0、transformers 5.24.0、peft 0.22.0。保留现用 `models/keep-lora` 和 `models/recall-lora`。
4. 在独立目录激活训练 venv，把 `BASE` 设为该机原始模型目录的绝对路径。检查 `nvidia-smi` 和 `python -c "import torch; print(torch.cuda.get_device_name(),torch.cuda.is_bf16_supported())"`。训练入口会再次核验底座、历史数据、旧 adapter 一致性记录和分词后的内容哈希。若有已有同名运行，先核对进度。不要覆盖、删除或重复启动。

## 训练

从解压根目录依次运行，每条退出码须为 0。默认 check 仅分词，无梯度。两次训练各自写一个全新目录，观察该目录的 train.log 与 manifest.json。只在第一个已归档后再跑第二个。

```bash
python training/recall/task-v2/launch.py check --base "$BASE"
python training/recall/task-v2/launch.py fresh --base "$BASE" --out training/runs/judge-q3r-0.6b-20261213-1
python training/recall/task-v2/launch.py resume --base "$BASE" --out training/runs/judge-q3r-0.6b-20261213-2
```

- A 为现用权重。C 即 fresh，从原始底座新建 q/v LoRA，alpha 16。B 即 resume，从旧召回 LoRA 初始化新运行，保持其 alpha 32，重新建优化器。两者均冻结底座，秩 16，学习率 2e-4，AdamW，固定学习率，batch 16，bf16，3 轮，种子 0，只学 strict。OOM 可用 train.py 的微批 8、累积 2。两组除了初始化还存在 alpha 差异，按完整方案比较。
- 依照 [训练规范](../../../docs/TRAINING.md) 用内部 dev 的最低逐样本平均对数损失选轮。每轮保存权重。启动器自动跑 100 条 dev 复算，最大绝对差不得超过 0.001。将两份完整 run 目录带回本机仓库的 training/runs 下，保留所有检查点。只用开发集选择一个候选，打平优先 fresh。冻结其哈希后再看验收结果，禁止用测试集追选另一个候选。
- 本轮加载 [rows.jsonl](reviewed/rows.jsonl)。[Codex](reviewed/codex.jsonl) 和 [Qwen](reviewed/qwen.jsonl) 各 1,000 组，快照按 LF 保存。写手工作稿可继续变化，不参与本轮加载。单组只有一个 fact，yes 和 no 各转成一个独立的严格判断。部分题刻意共用同一问题，对不同事实贴相反标签，必须同组切分。
- Qwen 当前稿比首版改动 210 组，其中原训练 139 组、原开发 23 组、原排除 48 组。Codex 对当前 Qwen 稿逐组做了一轮语义复核。将 [首次排除表](exclude.json) 与 [复核决定](review.json) 合并，恢复已改写的 Q0700，更新 4 组原有原因，新增隔离 91 组。Q0679 改写后不再触发原自动去重。Q0051 统计封网期发版需要日期范围，Q0979 询问超期报销需要补充说明，两题的负例都应使用记忆。Q0687 的标注要求不能决定交付时间。上述三组均已隔离。完整原因见复核清单。此次为单个模型的复核，仍可能漏掉错标和模板相似题。
- 清洗按归一化、数字遮罩后三字符 Jaccard、本地 BGE-M3 余弦和连通分组处理，保留有意构造的正负对照。文本 0.50 或向量 0.93 起同组，更强的相似关系同时命中两个字段才按组去重。与旧训练或评测文本相近的新增题隔离。写手之间的行文差异可能影响泛化。重新清洗用 `python training/task_recall.py --embedding <BGE目录> --seal <新目录>`，稿件变化后需重新复核并绑定新哈希。保留本轮快照，重核分词和训练入口后才能切换版本。
- 2,000 组排除 194 组，保留 Codex 1,000 组、Qwen 806 组。新增训练 1,636 组、开发 170 组。旧训练去掉与 T12 重合的 24 对，保留 23,304 对，旧开发 2,592 对。最终训练 **26,576 对**，开发 **2,932 对**，截断 0。脚本核对逐条编码 SHA-256。新增开发集不能充当独立盲测。

## 验收

Qwen 保留的 187 组 generic 中，负例有 114 条含“一般”，正例为 0。独立盲测定稿前请作者注意两种措辞都要覆盖，例如正例用“一般”询问本团队惯例，负例不用“一般”询问行业知识。已经封存的盲测不改题。验收时单列这两种情况，检查是否靠用词猜标签，仍执行逐题门禁。

以下命令只在本机完整仓库运行。训练包不含历史评测数据。历史评测在带 PEFT 的 WSL 环境，服务和盲测在 Windows 原生模型 Python，需 psutil。把 RUN 设成已选中的那一个目录。将训练 run 拷回后在评测环境复算 dev 再执行历史回归。WSL 可用本机已验证的 `/root/ledger-training-20261208/venv/bin/python`。

```bash
BASE=../hermes-optimization/vendor/models/qwen3-reranker-0.6b
python training/train.py --recipe v4 --task judge --base "$BASE" --task-v2 training/recall/task-v2/reviewed --out "$RUN" --verify
python benchmarks/task_gate.py history --candidate "$RUN" --base "$BASE"
```

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$base = "../hermes-optimization/vendor/models/qwen3-reranker-0.6b"
$bge = "../hermes-optimization/vendor/models/bge-m3"
D:\python\python.exe benchmarks/task_gate.py service --candidate $RUN --base $base --embedding $bge
D:\python\python.exe benchmarks/task_gate.py blind --candidate $RUN --base $base --embedding $bge --blind $BLIND --blind-sha $SHA
```

- history 逐题比较 J-H 360 条与 J-T 36 条，并另报去 T12。J-dev 258 条只作开发用途。service 用独立临时库对比 100 题语义、双跳样本和 24 道真实消息入口任务题。默认三次，CUDA 和两个 adapter 都须加载。记录延时和显存。keep 权重保持不变，还要按原规范复查 K-T1 至 K-T3 的提醒行为。
- 逐轮检查原有命中、名次、末尾全文和目标指针，不允许用其他题的进步抵消退步。禁止增加任何题的新错误全文、非目标指针。盲测每轮还须多命中至少一题或减少至少一题误召。现用 KEEP=0.20，原系数不变，旧报告中 KEEP=0.03 的数不能混用。各入口的报告在 run 的 results 下。退出码非零、降级、缺任何验收项或无盲测，均不发布。即使通过也先给用户报告，现用模型不自动切换。
- 盲测由未参与训练写作的独立作者另写并保管，先登记文件 SHA-256。至少 50 组全新合成情景，每组一条事实，适用与不适用各一句，覆盖六类难点和双语。UTF-8 JSON 数组，每个对象为 `id, fact, applies, out_of_scope`，id 用短英文代号，不超过 40 字符。避免与任何已知训练和验收题复用故事。使用干净文件，禁止拿开发集改写。门禁会复核哈希和文本重叠，语义边界由独立作者复核。没有独立题时可训练、可跑回归，结论保留。
- 记录漏召是在进入精排之前还是之后，尤其关注同主题不同任务。若任一门禁失败，保留原版本和候选报告，不调线上阈值，不为通过门禁重写验收题。

## 收尾

临时任务记忆为 #452。2026-12-12 已在 Windows 本机用现用模型执行 service 的一次 A/A 对照。133 题逐题无差异，正例命中分别为 60/60、6/6、11/12，负例有全文分别为 8/40、1/3、8/12。这是脚本自检。明天仍须在同一环境对候选和基线重新做完整比较。

完成本轮训练并归档，向用户报告两个运行、选中轮次、回归与尚未完成的独立验收。用户要求训练完成就删除临时任务记忆。用 fact_store search 找到标题为“临时任务｜3080 召回训练完成即删”的记录，get 核对内容和当前 rev，再用 forget 且 expect 带该 rev，复查删除结果。只删这条临时任务，不删 #430、其他记忆或训练档案。若训练中断需接续，保留该条。
