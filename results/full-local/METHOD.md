# 评测方法和复算

## 先分清测到了哪一层

|环节|控制方式|结论适用范围|
|---|---|---|
|入库|同一题在所有系统里使用相同的带日期文本和来源 ID。关闭各家远端抽取，检索不看标准答案、题型或证据标签|本地检索链路。未测各家从聊天自动形成记忆的能力|
|取证|每题只提交一次原文问题，正文保留原排名，最多 5 条。Ledger 用显式召回，超出 5 条的正文和指针另记|单回合读取。未测智能体追问、指针读取、自动提醒和线上重复抑制|
|阅读|按来源 ID 取同一份正文，只有日期、文字、问题和统一系统指令。无历史、工具、用户库或技能|同一读者能从给定证据得出什么答案|
|评分|LoCoMo 复算两套可答题 F1，单列严格拒答。LongMemEval 另做匿名语义判分|不与不同提炼方式、生成模型或裁判的公开分数混排|
|修订|在独立临时库里指定要改的事实，测试真实写入、版本推进、读回和过期写入|只检验写入契约，不衡量自动发现知识冲突的能力|

### LoCoMo

数据来自 snap-research/locomo 的 data/locomo10.json。按文件顺序，先导段是索引 0 的 conv-26。新增 9 段是索引 1 到 9 的 conv-30、41、42、43、44、47、48、49、50。先导段用于早期探索和设计对照，单列新增 9 段更适合检验稳定性。指标按题汇总，逐段胜负另列。只有 10 段对话，同段题目不独立。

- 5,882 条发言单独入库，加会话日期、说话者和数据包自带的 observation，只匹配来源 ID 精确相等的条目。多来源摘要可能未匹配。显式换算 yesterday，其他相对日期保留原文。不输入图片。正文取前 499 个字符并去掉零宽连接符 U+200D。
- 答案、类别、证据标签均未进入提取或检索。1,540 道非对抗题都计答案分，13 道没有可完整映射的来源，余下 1,527 道计证据。446 道对抗题有相似干扰语句，返回正文不能直接判为错误。
- 题型 1 至 5 对应多跳、时间、开放域、单跳、对抗。先导版 F1 基于小写单词多重集，逐题平均。上游 F1 另按 task_eval/evaluation.py 的非对抗题算法复算，不使用其针对另一种拒答措辞的匹配方式。两个 F1 都可能低估语义等价的短答案。
- 两条额外基线分别给读者空正文、BGE-M3 归一化余弦前五。空正文使用相同的仅凭笔记作答指令。BGE 基线和 Mem0 的重合程度按整个输入摘要核查。

### LongMemEval-S

用 xiaowu0162/longmemeval-cleaned 的 longmemeval_s_cleaned.json。500 题中，取全部 knowledge-update 和全部 ID 以 _abs 结尾的题，交集 6 道只进拒答组。共 72 道可答更新题和 30 道拒答题。其余 398 道未测。每题用完整历史中的用户发言，未用 oracle 缩减历史。没有纳入助手发言，尤其可能影响询问助手曾说什么的拒答题。

- 4,872 个会话，24,989 轮用户发言。折叠空白、去掉 Unicode Cf 字符、按 455 字符分块，每块加会话日期和 User 标记。所有路线统一排除空文本或 Ledger 内容检查不收的 30 个单元，保留 28,495 个块，在每题内按含日期的完整文本去重 116 个，得到 28,379 个入库块。源 ID 用 S、T、P 表示从零开始的会话、轮次和分块。
- 全部 154 轮带 has_answer 标记的发言均来自用户并至少留下一个块。其中 144 轮属于更新题，另 10 轮分布在 9 道拒答题。拒答题全部排除在证据评分之外。评估更新题时，只要命中一块即视作命中该来源轮次。最新标注按时间戳和轮次选取，不能直接当成标准答案。题 618f13b2 的标注顺序和时间顺序相反。
- 每条路线按题隔离。Ledger 为每题建立新 SQLite 库。共用模型进程，逐题恢复临时库、同步索引、比对所有向量对应正文及标签的哈希。Mem0 每题独立 Qdrant 集合和 user_id，入库批量计算原生向量，add 保留 infer=False，查询走原生 search。Hindsight 按题另建 bank。Claude-Mem 用独立 project。所有返回 ID 都要能映射回该题输入。
- 修订对照只选恰有两个有标记的来源且均未分块的 60 题，按日期和发言次序给定新旧对。使用临时事实的同一旧 rev 预先准备两个修改。写入后一轮，再尝试用过期 rev 写回旧内容并读回核查。这个步骤使用标签，与五组检索和读者输入完全分离。两轮发言也未必是互斥状态。

### 读者与裁判

读者为 DeepSeek deepseek-v4.1-flash-1017，temperature 0，关闭思考，输出上限 96 tokens。固定系统指令要求只依据笔记、简短作答、证据不足返回 UNKNOWN。LongMemEval 额外给提问日期。相同模型、系统指令和逐字相同的输入按 SHA-256 复用输出，计分仍按每题每组各一次。另有[指针重答实验](pointer-diagnostics.md)，在首轮严格拒答后才尝试再读一条，未并入五组主表。逐题文件保存实际用量、结束原因和回答。未传本机记忆或环境信息。最高合计 8 个在途请求。

LongMemEval 在问答完成后使用上游 evaluate_qa.py 里的更新题及拒答题提示词，只提取文本常量，不执行下载的代码。单独给判分模型问题、参考答案或解释、被评回答，隐藏路径、排名及证据。判分也用同一 DeepSeek，temperature 0，输出上限 10 tokens，校验只返回 yes 或 no。相同判分输入复用结果。同模型自评与人工或独立裁判有差异，因此同时保留严格拒答和原始回答。检索阶段与读者均见不到参考答案。

### 本地路径与资源

|路径|本地配置|
|---|---|
|Ledger|工作区基于 7a9f6a1。BGE-M3、Qwen3-Reranker-0.6B、仓库 recall-lora 和 keep-lora。LoCoMo 每题预热一次再测 HTTP。LongMemEval 用同一核心和本地模型服务，计独立库同步完成后的单次进程内调用。显式召回不会触发真人提示词的保存提醒|
|Hindsight-local|hindsight-api-slim 1.3.2、pg0-embedded 0.18.1、BGE-M3、hs-rerank-1、verbatim，关闭 LLM 和归纳。日期进入正文，未另写专用时间字段|
|Mem0|mem0ai 2.2.1、Qdrant client 1.20.1 本地模式、BGE-M3，未安装 fastembed 与 spaCy，关闭生成式抽取|
|Mem0-plus|同一 Mem0 包，添加 fastembed 0.9.1、Qdrant/bm25、spaCy 3.8.21、en_core_web_sm 3.8.0。这是本次配置名。依赖同时变化，不能把差异单独归给 BM25|
|Claude-Mem|17.3.8，Bun 1.4.5，隔离 worker，Chroma 关闭。用 memory/save 和普通 search。标题仅来源 ID，耗时不含再次取详情。未测完整代理、时间线或自动压缩|

本机为 i7-12650H、约 16 GiB 内存和 RTX 4060 Laptop 8 GiB。GPU 任务依次执行，部分 CPU 建库及云端阅读并行。检索 P50 / P95 含各自调用边界，排除建库、答题与判分。模型加载、预热方式、后台负载不同，单次计时用于判断量级。缺少分组功耗、峰值显存和机器购置摊销，未折算单题硬件费用。正文计数不含工具协议、服务外壳和指针。实际在线注入还取决于宿主和额外正文。

## 复算与重跑

### 只做本地复算

从仓库根目录运行。数据与分词器使用各发布者的公开文件。仓库随附检索、回答和判分回执，复算不读取订阅密钥。请使用安装了项目依赖及 requests、psutil、tokenizers、regex、nltk 3.9.2 的 Python 3.11 环境。分词器目录里需要 Qwen/Qwen2.5-0.5B-Instruct 的 tokenizer.json。数据和评分模板文件均在脚本里固定校验值。

~~~powershell
$env:PYTHONPATH = "src;benchmarks"
$env:PYTHONUTF8 = "1"
$t = Join-Path $env:TEMP "aml-cross12"
New-Item -ItemType Directory -Force -Path $t | Out-Null
$d = Join-Path $env:TEMP "aml-locomo10.json"
$l = Join-Path $t "longmemeval_s_cleaned.json"
$j = Join-Path $t "official_eval.py"
$tok = Join-Path $env:TEMP "aml-qa-qwen25-05"
New-Item -ItemType Directory -Force -Path $tok | Out-Null
if (!(Test-Path $d)) { curl.exe -fL https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json -o $d }
if (!(Test-Path $l)) { curl.exe -fL https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json -o $l }
if (!(Test-Path $j)) { curl.exe -fL https://raw.githubusercontent.com/xiaowu0162/LongMemEval/main/src/evaluation/evaluate_qa.py -o $j }
if (!(Test-Path "$tok/tokenizer.json")) { curl.exe -fL https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/main/tokenizer.json -o "$tok/tokenizer.json" }
python benchmarks/full_report.py $d $l $j $tok
python benchmarks/pointer_diagnostics.py $d
~~~

每次复算依次核对数据指纹、题目顺序、来源映射、读者输入摘要、分数、拒答、判分输入和修订回执，并要求先导段的逐题 token 数与上轮一致。输出 metrics.md、metrics.json 和 queries.csv。CSV 的 index 是各自数据集中从零开始的会话索引或筛选后样本索引，qid 是会话内问题编号或 LongMemEval 原题 ID，cat 的 6 指更新，5 指对抗或拒答。LongMemEval 的 latest、correct 只在相应任务中解读。

### 从头运行

下面列出本轮实际路径的串行复现方式。需准备上述本地模型、双适配器、三个独立的对手 Python 环境、Claude-Mem 包及 Bun。使用新的评测工作副本和空的临时目录，保留先导段旧版读者回执供复算校验。本轮的本地版本包括 Python 3.11.4、torch 2.11.0+cu128、sentence-transformers 5.5.0、transformers 5.8.1、tokenizers 0.22.2。不要与已有评测进程同时运行。LoCoMo 输出按组写入，LongMemEval 和远程缓存按题续跑，切换模型、参数或语料时须使用新的输出和缓存路径。临时目录随系统清理，原始结果在本目录及上一级 results 中。

~~~powershell
$env:HF_HUB_OFFLINE = "1"
$env:MEM0_TELEMETRY = "false"
$models = "D:/hermes/services/semantic-memory/models"
$base = "$t/base/Scripts/python.exe"
$plus = "$t/venv/Scripts/python.exe"
$hind = "$t/hind/Scripts/python.exe"
New-Item -ItemType Directory -Force -Path results/full-local | Out-Null
$env:AML_BENCH_LME = "0"
foreach ($i in 0..9) {
    $env:LOCOMO_INDEX = "$i"
    python benchmarks/locomo_local.py $d $models ledger $i
    python benchmarks/locomo_local.py $d $models bge $i
    & $base benchmarks/local_peers.py mem0 $d "$models/bge-m3"
    & $plus benchmarks/local_peers.py mem0-plus $d "$models/bge-m3"
    & $hind benchmarks/hindsight_local.py $d "$models/bge-m3" "$t/hs-rerank-1"
    python benchmarks/claudemem_local.py $i
}
python benchmarks/lme_ledger.py build
python benchmarks/lme_ledger.py replay --models $models
python benchmarks/lme_ledger.py revision
python benchmarks/claudemem_local.py lme
& $base benchmarks/lme_mem0.py mem0 $l "$models/bge-m3"
& $plus benchmarks/lme_mem0.py mem0-plus $l "$models/bge-m3"
$env:AML_BENCH_LME = "1"
& $hind benchmarks/hindsight_local.py $l "$models/bge-m3" "$t/hs-rerank-1"
~~~

以下是会产生订阅调用的独立阶段。脚本按环境变量 QWEN_BASE_URL、QWEN_API_KEY 访问本次使用的端点，不保存密钥。省略 --run 只核对缓存和待发数量。按顺序运行，多个进程并行时需合计控制并发，同一缓存只用一个写进程。

~~~powershell
python benchmarks/shared_reader.py $d --cache "$t/deepseek.jsonl" --run --jobs 7
python benchmarks/shared_reader.py $d --control none --cache "$t/deepseek.jsonl" --run --jobs 7
python benchmarks/shared_reader.py $d --control bge --cache "$t/deepseek.jsonl" --run --jobs 7
python benchmarks/shared_reader.py $d --pointers --cache "$t/deepseek.jsonl" --run --jobs 7
python benchmarks/shared_reader.py $l --lme --cache "$t/lme-qa.jsonl" --run --jobs 1
python benchmarks/shared_reader.py $l --judge-script $j --cache "$t/lme-grade.jsonl" --run --jobs 1
python benchmarks/full_report.py $d $l $j $tok
python benchmarks/pointer_diagnostics.py $d
~~~

### 指纹

|文件|SHA-256|
|---|---|
|locomo10.json|79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4|
|longmemeval_s_cleaned.json|d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442|
|LongMemEval evaluate_qa.py|ecce9c4c79dc89d99534ac17b383a5cbb5b9f0c69ee98adaf0684742e3d95251|
|LoCoMo task_eval/evaluation.py|8e3be5d57ff2ff9ec5cd05939592f468c5f3f1fd95d13e431932bdf6bf0fd6fd|
|recall-lora 适配器|5cbe35ca4e4d38bc4dcbdfc607f1e7b8d12d59f9b73cde74e7eef1569e12bde8|
|keep-lora 适配器|2f1e044da58070ccf9df9f712c6e639eab399863a205171e77198ead15ea7db6|
