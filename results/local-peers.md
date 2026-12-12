# 本地记忆检索横评 · 2026-12-12

沿用 [第一轮协议](locomo-local.md) 和其中 Ledger、Holographic、BGE、无记忆的原始回执。新增的检索配置与补位实验均已跑完同一个本地读者。[所有配置的汇总、P95 和漏题编号](peer-metrics.md) 由脚本从逐题回执生成。原题编号从 0 开始。数据源为 snap-research/locomo 的 data/locomo10.json，第一段对话。419 条记录，199 问，149 题检索，152 题答案词元 F1，47 题对抗。未测整个数据集，也未测各家自动提炼。单次运行，硬件为 RTX 4060 Laptop。未采集各组显存峰值、功耗或全流程延迟。

## 怎么看差距

|本地路径|前一条命中|前两条|前三条|前四条|前五条|多跳找齐 /31|时间找齐 /37|开放域找齐 /11|单跳找齐 /70|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Hindsight 本地精排|86|100|108|116|118|6|36|5|52|
|Ledger|81|102|105|107|111|4|33|4|52|
|Mem0 加可选组件|71|87|96|104|109|6|35|2|49|

Ledger 给读者共 593 条正文，另两组各 995 条。只比较前五条会同时测到排序与主动少发的影响。Hindsight 比 Ledger 多命中 7 题，实际是各有 14、7 道对方没命中的题。两者分别有 99、93 题找齐。Mem0 加可选组件与 Ledger 分别有 10、12 题对方漏掉。样本来自同一段对话，差异不能外推为产品排名。

## 可复查的失败类型

- 31、48、76 的正确证据出现在 Ledger 指针中。31 问六月露营，正文给 D18:19，D4:8 只在指针。读者没有主动查工具的机会。
- 72 问朋友收养孩子的时间，正文 D17:4，证据 D17:3。139 问朗诵主题，给出 D17:19 和 D17:17，漏掉中间的 D17:18。38 道零命中题中有 11 道能在同一会话相邻一轮找到至少一个标注。
- 144 问儿子如何应对事故，系统给了事故相关 D18:1–4，遗漏反应 D18:6–7。Mem0 加可选组件、Claude-Mem 和 Hindsight 本地精排都命中至少一条。可把事件与当事人的反应拆开训练。
- 49 的原题有拼写错误 fesetival，90 使用简称 Mel。两题 Ledger 均未给正文，Mem0 加可选组件与 Hindsight 本地精排均命中。需要另外构造仅改变拼写或简称的对照，尚不能断言原因。

## 补位实验

固定 Ledger 原顺序，仅在正文不足五条时补入，全部重新答题。离线回放不代表实装延迟。用观察过的题设计实验，有过拟合风险。

|补位方式|命中|找齐|F1|平均 tokens|对抗题返回正文 /47|
|---|---:|---:|---:|---:|---:|
|不补|111|93|31.15|189.5|45|
|优先指针|114|96|30.94|215.4|46|
|裸向量补满|116|94|31.61|280.6|47|
|同会话相邻发言最多两条|116|98|31.81|245.9|45|
|SQLite FTS5 只补一条|116|97|32.81|227.6|47|

词法补位在 107、132、137、139、144 上增加命中，但读者对 47 道对抗题全部没有严格拒答。优先在未看过的对话上测试已有正文且问题中有明确实体时的补位。邻句仅对保存了会话来源的记录有意义，不能用相邻数据库 ID 代替。任何方案都需复测工程规则误召。未修改服务、权重或日常配置。

## 值得借鉴的做法（候选，尚未决定实施）

**优先保持高信噪比。** 长任务中，每次真人提示多等约一秒通常可以接受，错误规则却可能影响后续许多步。主要能力接近各项最优者的九成可作为取舍参考，无须逐项追平。优先尝试在相同正文预算内把正确证据排到前面。

|参考项目|值得试的做法|证据与限制|
|---|---|---|
|Hindsight|让两套精排模型给同一批候选打分，重点看事件、人物和时间是否都匹配。|本地精排的时间题找齐 36/37，Ledger 为 33/37。尚未分离候选池、排序和展示数量的影响。|
|Mem0|把 BM25 词法匹配作为排序信号，用稀有词帮助区分相似事实，沿用现有正文筛选。|增强配置比基础版多找齐 7 题。多项依赖同时改变，尚不能单独归因于 BM25。|
|Claude-Mem|借鉴按需查阅时间线的思路。保留来源关系，只在需要补证时查原对话前后句。|Ledger 漏掉的 38 题中有 11 题的证据紧邻已召回发言。本次仅测 Claude-Mem 普通搜索，未测时间线工作流。|
|Graphiti|探索用实体关系和有效时间区分同名对象、历史状态与现行规则。|仅测过原始事件全文搜索，关系图收益仍待验证。|
|Engram|保留轻量词法查询作为明确关键词查找或模型不可用时的备选。|本地查询耗时低，完整自然问题命中少。暂不为追求速度调整默认召回。|

**暂缓自动补位。** 在 149 道证据可核对的题上，词法补一条多带来 5 条标注证据和 96 条未标注正文。未标注不一定有害，后续需在新对话和同项目不同任务的反例上，分别检查漏召、错误规则注入、正文精确率和 Token 开销。指针与邻句可优先考虑按需读取。

## 版本、边界与复算

- Mem0 2.2.1，Qdrant client 1.20.1 本地模式，infer=False，BGE-M3，top_k=5。基础环境不含 fastembed 和 spaCy，逐题顺序与裸向量完全一致。增强环境装 fastembed 0.9.1、Qdrant/bm25、spaCy 3.8.21、en_core_web_sm 3.8.0，numpy 1.26.4、tokenizers 0.22.2。两组使用不同依赖环境，不能将差异单独归功于 BM25。原运行退出时 Qdrant 析构告警，199 条回执已写全，脚本后补显式关闭。
- Hindsight API slim 1.3.2，pg0-embedded 0.18.1，BGE-M3，verbatim，禁用 LLM、观察归纳。分别测 rrf 和 hindsight-ai/hs-rerank-1。会话日期写在正文，未写入专用时间字段。两次独立建库。RRF 49 题命中，换本地精排后 118，值得复查候选顺序和精排开销。
- Claude-Mem 17.3.8，Bun 1.4.5，隔离 worker，关闭 Chroma，memory/save 与普通 search，标题仅来源 ID。读者按索引取相同正文，计时不含再取详情的往返。没有测试智能体多步检索。
- Engram 3.7.2 原生 MCP，导入后逐条校验。all、any 用完整自然问题，keys 取长度至少三的两个低频英文词做 AND。all 仅 2 问返回，any 只有 69 种返回序列。合成标题及同一导入时间影响排序，未测试 agent 自行构造查询。
- Graphiti Core 0.32.1 + Relate 1.0.1，直接保存 EpisodicNode，只测 episode_fulltext_search。没有构造实体关系图，不代表 Zep 或完整 Graphiti。
- 原始载荷与语义读取接口不同。P50/P95 是各自检索路径时间，未统一服务边界与预热。答题只传前五条正文，令牌不含索引、工具或指针。严格拒答只认 UNKNOWN，返回干扰证据也可能帮助辨伪。

项目根目录 PowerShell，沿用第一轮模型路径。临时环境放在本机 TEMP 下 aml-cross12，可能被系统清理。Mem0 基础版须在未装可选组件的环境先跑。Claude-Mem 使用该目录下 package/bin/bun.exe 和 package/plugin/scripts/worker-service.cjs。下列命令重跑已装增强环境与其他本地配置。

```powershell
$env:PYTHONPATH='src;benchmarks'
$env:HF_HUB_OFFLINE='1'
$env:GRAPHITI_TELEMETRY_ENABLED='false'
$t="$env:TEMP\aml-cross12"
$d="$env:TEMP\aml-locomo10.json"
$b='D:\hermes\services\semantic-memory\models\bge-m3'
$py='D:\python\python.exe'
& "$t\venv\Scripts\python.exe" benchmarks/local_peers.py mem0-plus $d $b
foreach ($m in 'all','any','keys') { & $py benchmarks/local_peers.py "engram-$m" $d "$t\e\engram.exe" }
& "$t\graph\Scripts\python.exe" benchmarks/local_peers.py episodes $d local
& $py benchmarks/claudemem_local.py
& "$t\hind\Scripts\python.exe" benchmarks/hindsight_local.py $d $b
& "$t\hind\Scripts\python.exe" benchmarks/hindsight_local.py $d $b "$t\hs-rerank-1"
& $py benchmarks/peer_replay.py
& $py benchmarks/locomo_reader.py $d "$env:TEMP\aml-qa-qwen25-05" 0 mem0 mem0-plus engram-all engram-any engram-keys episodes claudemem hindsight hindsight-local pointers densefill adjacent onefts
& $py benchmarks/peer_summary.py
```
