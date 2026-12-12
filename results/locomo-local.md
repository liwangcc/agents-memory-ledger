# LoCoMo 本地对照，2026-12-12

选公开数据第一段对话（索引 0），419 条发言。工作区基于 7a9f6a1。RTX 4060 Laptop GPU，离线推理。未测功耗和分组峰值显存。只作单对话探索，不参与云端排名。

|方案|命中 /149|找齐 /149|答案 F1 /100|平均记忆 tokens|检索 P50/P95 ms|对抗题返回正文 /47|严格 UNKNOWN /47|
|---|---:|---:|---:|---:|---:|---:|---:|
|无记忆|0|0|3.91|0|0/0|0|25|
|BGE-M3 余弦前五|107|85|31.10|259.4|17.6/34.0|47|2|
|仓库内置 Holographic + BGE-M3|94|80|28.40|245.3|51.9/82.3|47|1|
|Ledger 双 LoRA 已加载|111|93|31.15|189.5|372.7/447.6|45|2|

每格依次为命中、找齐、答案 F1。149 题可定位全部标注，另 3 题只参加 152 题答案评分。

|题型（证据题/答案题）|裸向量|Holographic|Ledger|
|---|---|---|---|
|多跳 31/32|21，3，16.11|13，3，16.10|19，4，17.11|
|时间 37/37|33，33，35.45|31，31，32.20|33，33，30.26|
|开放域 11/13|6，3，9.65|5，2，6.96|7，4，6.97|
|单跳 70/70|47，46，39.64|45，44，36.00|52，52，42.52|

每条发言附会话日期、说话者及按单个来源 ID 精确匹配的 observation，截至 499 字符。仅 yesterday 显式换算。未使用图片或答题标注构建文本。多来源摘要可能未匹配。未评估自动抽取。三路只传前五条正文给同一读者，不含服务包装、指针和尾部。计数使用读者分词器。检索按标注 ID 集合判定。对抗题有相关干扰证据，返回正文不等于错误。拒答仅认 UNKNOWN（忽略大小写与末尾句号、感叹号）。

Qwen2.5-0.5B-Instruct 贪心生成 32 tokens 以内。自定义英文小写单词多重集 F1，逐题平均，不做语义或日期等价判断。Ledger 先逐题预热再走显式 HTTP 召回，Holographic 预热一次后走进程内 prefetch 和 HTTP 嵌入，裸向量走进程内单条编码。计时含各自调用路径，不含建库和回答。三者预热和接口不一致。未独立安装上游版本。旧的 locomo-0-* 两份回执是无日期合段诊断，不参与本表。

## 复现

从仓库根目录运行，使用配置好 CUDA、torch、transformers、sentence-transformers、psutil 和项目依赖的 Python。模型目录下放 bge-m3 和 Qwen3-Reranker-0.6B。脚本校验数据 SHA-256。Qwen/Qwen2.5-0.5B-Instruct 目录需含分词器与权重。

```powershell
$env:PYTHONPATH='src'
$env:HF_HUB_OFFLINE='1'
$data="$env:TEMP\aml-locomo10.json"
curl.exe -fsSL https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json -o $data
$models='D:\hermes\services\semantic-memory\models'
foreach ($mode in 'ledger','holo','bge','fts') {
    D:\python\python.exe benchmarks/locomo_local.py $data $models $mode 0
}
D:\python\python.exe benchmarks/locomo_reader.py $data "$env:TEMP\aml-qa-qwen25-05" 0
```

逐题回执见本目录 locomo-dated-0-*-qa.json。qid 为原始 qa 数组下标。fts 是附加的 SQLite FTS5 检索对照，未参与读者评测。
