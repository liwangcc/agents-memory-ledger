# 2B BF16 召回优先版 · 2026-12-19

**保留为离线实验，日常档维持原样。** 两套公开题的标注外正文都低于同题存档中召回第一名的上限。LoCoMo 多命中 93 道，LongMemEval 多命中 5 道，分别还差 60 道、1 道才能追平。历史任务混淆由 3 道增至 20 道，不建议日常启用。

本次以[此前实际检索](../recall-candidates-20261218/keyword-audit/README.md)为起点，复用本系统的服务回执和独立保存的 BF16 精排分。没有重训、重新部署对手、改线上配置或调用回答模型。公开题已用于过往研究，结果只代表这次对照，独立验收另做。以下“主档”指冻结的 2B BF16 第 3 轮 0.50 候选，与现网默认配置分开。

## 在同一噪声上限下比较

每题最多前五条正文。命中按至少一条标注证据计，找全按全部目标都有正文计。额外正文等于正文条数减去逐题找到的不同标注证据数，含重复片段。它是噪声的代理指标，未标注不一定无关。指针单列。两套题的预算各自检查，不能互相抵消。对手取本地同题存档中命中最多者，并列时取额外正文更少者。两套都是 Hindsight local。LongMemEval 另一并列者 Mem0+ 为 72 道、额外 374 条。这里只比较检索证据。

| LoCoMo，1,527 道可对齐题 | 命中 | 命中率 | 找全 | 证据 / 2,329 | 正文 | 额外正文 | 正文 token |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 主档 | 1,112 | 72.82% | 925 | 1,244 | 3,026 | 1,782 | 201,570 |
| **召回优先版** | **1,205** | **78.91%** | 1,007 | 1,386 | 5,860 | **4,474** | 371,747 |
| Hindsight local | 1,265 | 82.84% | 1,050 | 1,473 | 7,635 | 6,162 | 503,139 |

- 上限还有 1,688 条余量。主档原有命中全部保留，找全多 82 题，多找到 142 条证据。新增命中的第一条正确正文中，59 道来自指针转正文，31 道来自两路共同候选，3 道来自仅 BM25 补入的候选。与第一同题比较，本版独命中 86 道，第一独命中 146 道。10 个对话库中本版胜 1 个、平 2 个、负 7 个。
- 另有 459 道缺少可对齐证据的题，给正文的题数由 276 升至 427，正文由 486 增至 1,583 条。对照第一给了 459 题、2,295 条。单独列出，未把这些题全部视为空题。
- 原主档只给目标指针的 113 道中，本版找回 60 道，其中也有通过其他候选找回的题。这与上面的 59 道按首条新命中的来源计数，分组依据不同。

| LongMemEval 更新子集，72 道可答和 30 道空题 | 命中 | 最新 | 找全 | 证据 / 144 | 正文 | 额外正文 | 空误 / 30 | 正文 token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 主档 | 66 | 57 | 50 | 117 | 201 | 84 | 12 | 16,652 |
| **召回优先版** | **71** | 67 | 65 | 137 | 329 | **192** | **16** | 26,577 |
| Hindsight local | 72 | 70 | 70 | 142 | 510 | 368 | 30 | 40,640 |

同一发言的片段按一条证据计，额外片段仍占位。噪声包括空题的正文。命中率从 91.67% 到 98.61%，新增 5 道中 4 道通过指针转正文命中。上限还有 176 条余量。空题误发增加 4 道。最新证据和找全各差 3 道、5 道，命中最多只能与第一打平。

两表 token 使用同一 2B 分词器逐条编码原始正文再求和，不计特殊符号、外层提示、指针和显示样式。计分题中本版另留 420 和 9 个指针，其中 359 和 6 个没有对上标注。这些指针未计入正文。实际线上开销、回答正确率和新方案延迟尚未实测。

## 为什么继续降门槛不够

[同环境核对](audit-wsl.json)把新版本 LoCoMo 的 322 道未命中按能否追加目标分成四组。按顺序归入第一种适用情形，每题一次。

| 当前限制 | 题数 |
|---|---:|
| 原首轮精排、指针和全库 BM25 前五的并集中均无目标 | 222 |
| 并集中有目标，姓名匹配挡住 71 道，查询检查挡住 2 道 | 73 |
| 有合格目标，但主档前五已满 | 3 |
| 有合格目标且主档有余位 | 24 |

即使最后 24 道全中，保留主档前五顺序、候选范围和资格检查时，乐观上限也只有 **1,229/1,527**。超过对照需至少 1,266 道，仍需从其他环节净增至少 37 道。LongMemEval 剩余 1 道只给了正确指针，补充正文未通过姓名匹配。在这些归因中，“未通过姓名匹配”只表示此项检查拒绝了候选，不能推断拒绝一定错误。

下一步最值得在新内部开发库做的实验有两项。先比较原始向量前五、前十和词法合并后的可达率，固定每题精排对数并保留原第二跳。再比较只有 ID 标题与从写入时可见记录提取实体别名的差异，保留同名异人、跨项目、过期事实和空题对照，逐一检查错误放行。给对手相同原文和同等元数据权限。冻结前看内部开发集，公开回放只报告冻结结果，保留独立盲测。不要根据这里的漏召题制作特例或放松访问限制。

## 方案和开发选择

[选择程序](../../training/runs/analysis-20261219/challenge.py)在内部 J-dev 与场景开发集上检查 30 个组合。原 0.50 展示门槛、权重和融合系数不变。分组各自的额外正文均值不超过两套参考值中较严的 368/102。两组命中率等权，打平依次比较找全率、证据召回率、额外正文、空题误发、更高补充门槛和更小的弱候选上限。公开上限是事后验收指标，不能在推理时知道实际错误条数。

1. 固定原前五正文和顺序，保留原先入榜的第二跳。查询不允许扩展时直接返回，追加项先做可见性检查，符合条件的指针按原顺序优先。
2. 按原首轮返回顺序和 BM25 顺序融合。每路出现一次加 1/(3+名次)，名次从 1 开始。BM25 候选再加 0.5 倍融合分，词法标记为真，最近标记为假。并列保持原生优先的首次出现顺序。仅 BM25 候选须过补充分数下限。
3. 无正文无合格指针时，BM25 最高融合分低于下限则返回空。下限从 0.001、0.005、0.02、0.05、0.16、0.50 中选得 **0.02**。单路弱候选的补位上限从 1 到 5 中选得 **3**。此后补位须两路都命中或 BM25 候选融合分达到预先固定的 0.16。最多五条，不重复 ID。
4. 相同参数跨套使用。排名函数只接收本系统的候选与精排信号，没有题库、题号、标签、是否有答案或对手输出。资料载入和核验使用带标注的公开题文件，排名与最终计分分开。没有物理隔离到独立机器。

| 开发回放 | J 命中 / 135 | 场景命中 / 68 | J 和场景额外正文 | 两组空误 / 143 |
|---|---:|---:|---:|---:|
| 主档 | 125 | 67 | 39 + 7 | 10 |
| 召回优先版 | 132 | 68 | 341 + 120 | 20 |
| 分组五折留出 | 129 | 68 | 316 + 109 | 20 |

开发和历史题仅有短候选表，按缓存中的正文和关键词做词法检索，缺少动态第二跳。五折反映选择稳定性，内部开发也参加过选轮。公开题用同一词法算法重建各自全库 BM25 前五。补充精排分来自本系统旧回放缓存，读取不含独立 ID 标题的原文，原主档则用正式写入的 ID 标题。两者不是相同输入的全流程重跑。公开库按独立、无实体表和无重复历史的平面文本处理，不能用于私人库。没有额外人工关键词或其他系统的分数参与排序。

## 历史回归

[回归结果](history.json)统一截到前五。J-H 命中由 151/165 到 156/165，可答题错正文由 24 增至 363，含空题的非目标正文由 38 增至 442，空题误发由 14/195 增至 26/195。J-T 目标由 17/25 到 19/25，去掉 T12 后由 16/24 到 18/24。混淆由 3 行增至 20 行。高召回代价太大，日常使用保留原候选。

## 复核

[实验冻结](verified.json)和[核验汇总](summary.json)保存输入、代码与结果指纹。首次[冻结](frozen.json)后，回放在读取逐题输出前因录错公开输入清单指纹而停止。保留[原脚本](../../training/runs/analysis-20261219/initial/)和首次清单。[校验程序](../../training/runs/analysis-20261219/check_lock.py)逐字节检查仅修正了输入指纹和新清单路径。开发曲线、选中参数、权重均未修改。复跑得到同一份输出和汇总。

实际打榜用 WSL Python 3.11.15，未装可选的 snowballstemmer。Windows Python 3.14.9 安装了 3.1.1 版，在同一份输出上做[诊断](audit.json)时将 26 道判为有合格候选且尚有余位。WSL 为 24 道，差异来自姓名匹配。[Windows 进程内临时禁用该依赖](../../training/runs/analysis-20261219/check_stemming.py)后，全部诊断与 WSL 一致。两边核算同一批输出时命中和噪声一致。没有用 Windows 重选结果，也未测得启用该库会新增多少命中。

在仓库根目录的 PowerShell 运行以下命令。使用[原训练手册](../../training/runs/RUN-20261218.md)的环境和先前用于公开题的本地缓存。全程离线，无需显卡，约 1 至 2 分钟。任一步非零即停，不改指纹、不覆盖旧结果。成功标志依次为 FROZEN、SAME POLICY、CHECKED、AUDIT OK、HISTORY OK 及 8 项测试 OK。

```powershell
$program = '/root/ledger-training-20261208/venv/bin/python'
$inputs = (wsl.exe -d Ubuntu -u root --exec wslpath -a "$env:TEMP").Trim()
if ($LASTEXITCODE -ne 0) { throw 'TEMP' }
$tokens = (wsl.exe -d Ubuntu -u root --exec wslpath -a "$env:LOCALAPPDATA\ledger-eval\instinct-2b-37e8252\tokenizer.json").Trim()
if ($LASTEXITCODE -ne 0) { throw 'TOKENIZER' }
$here = 'training/runs/analysis-20261219'
wsl.exe -d Ubuntu -u root --exec env HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 $program -B -X utf8 "$here/challenge.py"
if ($LASTEXITCODE -ne 0) { throw 'FREEZE' }
wsl.exe -d Ubuntu -u root --exec env HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 $program -B -X utf8 "$here/check_lock.py"
if ($LASTEXITCODE -ne 0) { throw 'POLICY' }
wsl.exe -d Ubuntu -u root --exec env HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 $program -B -X utf8 "$here/replay.py" "$inputs" "$tokens"
if ($LASTEXITCODE -ne 0) { throw 'REPLAY' }
wsl.exe -d Ubuntu -u root --exec env HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 $program -B -X utf8 "$here/audit.py" "$inputs"
if ($LASTEXITCODE -ne 0) { throw 'AUDIT' }
wsl.exe -d Ubuntu -u root --exec env HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 $program -B -X utf8 "$here/history.py"
if ($LASTEXITCODE -ne 0) { throw 'HISTORY' }
wsl.exe -d Ubuntu -u root --exec env HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 $program -B -X utf8 "$here/test_challenge.py" -v
if ($LASTEXITCODE -ne 0) { throw 'UNIT' }
```

另在 Windows 复核词干依赖差异，约 20 秒。成功应看到 AUDIT OK 和 STEMMING CHECK OK。

```powershell
$here = 'training/runs/analysis-20261219'
.\.venv\Scripts\python.exe -B -X utf8 "$here/audit.py" "$env:TEMP"
if ($LASTEXITCODE -ne 0) { throw 'WINDOWS AUDIT' }
.\.venv\Scripts\python.exe -B -X utf8 "$here/check_stemming.py" "$env:TEMP"
if ($LASTEXITCODE -ne 0) { throw 'STEMMING' }
```
