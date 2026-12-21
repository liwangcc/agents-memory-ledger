# 长对话验收集 L-A1：规格

2026-12-21 · 保管人 Claude

## 为什么要有

精排在长对话上的排序，至今只有 LoCoMo 和 LongMemEval 两套公开题可量。它们被看过很多遍，调参也用过，不算没见过的题。下一轮要拿新写的长对话训练库（`training/recall/long-20261220/`）去重训 2B 适配器和 hs，训完需要一份训练方没见过的长对话题来判。短事实那一头仍用 R-A3。

## 规模和格式

8 个库，中文、英文各 4 个，两人聊天和人与助手各半。每库 300 到 400 轮、50 题（single 18、time 10、multi 8、infer 5、update 5、none 4），共 368 道可答题、32 道空题。格式和写法与训练库相同（`training/recall/long-20261220/WRITER.md` 从「一个库长什么样」到文末），用同一个检查脚本，四项难度检查都要过。只做中文和英文。

| 库 | 设定 |
|---|---|
| `zh-chat-81` | 分别在两个城市带孩子的表姐妹 |
| `zh-chat-82` | 同一个登山社的两个老队友 |
| `en-chat-81` | Two siblings sharing the care of the family home and their parents' affairs |
| `en-chat-82` | Two graduate students who share a lab |
| `zh-assistant-81` | 跑网约车的司机 |
| `zh-assistant-82` | 一边上班一边备考证书的会计 |
| `en-assistant-81` | A wedding photographer |
| `en-assistant-82` | A farmer running a small orchard |

设定和训练库的 20 个、试写的 8 个都不同。

## 谁做什么

| 角色 | 谁 | 能看什么 |
|---|---|---|
| 出题 | Claude Fable 的隔离子代理，一库一个 | 只看写法说明和自己这个库的设定 |
| 盲标 | Gemini 的隔离子代理（没碰过训练和 3080 的新会话） | 只看对话和问题，看不到答案、证据和干扰标注 |
| 裁决 | 用户 | 出题人和盲标人不一致的题 |
| 老师、写手、训练执行人 | DeepSeek、GPT、操作 3080 的 Gemini 会话 | 都不看这份题 |

保管人只用脚本看计数，不读对话和问题的原文。

## 保管

出题时文件先落在本目录的 `private/`（不入库），每个库检查通过后移到仓库之外的保管目录并删掉这里的副本。封存时在本文件末尾登记每个文件的 SHA-256 前 12 位。训练库写完后，保管人自己用脚本和训练库查重（人名、连续字词重合），只报命中数。

## 怎么用

冻结一个候选之后量一次。候选池照产品的办法在每个库内建（向量加词法），看正确证据排在第几。对照是不挂适配器的 2B 底座和线上现用的组合。判线在候选冻结之前另行登记到本目录的 `plan.json`，登记之后不改。

## 给出题子代理的提示词

```text
You are writing one fictional long-conversation library. Follow the rules exactly.

Read exactly one file: C:\aiprojects\agents-memory-ledger\training\recall\long-20261220\WRITER.md
Use only its part from the heading "## 一个库长什么样" to the end: the format, how to write the conversation, how to write the questions, and the four difficulty checks. Ignore everything above that heading (it is about a different batch).

Your library: id <ID>, language <LANG>, kind <KIND>. Setting: <SETTING>. Invent the people's names and everything that happens. Use full names that are unlikely to be used by anyone else.

Write it as one UTF-8 JSON file at:
C:\aiprojects\agents-memory-ledger\results\long-acceptance-20261221\private\<ID>.json

Then run, from C:\aiprojects\agents-memory-ledger:
python training/recall/long-20261220/check.py C:/aiprojects/agents-memory-ledger/results/long-acceptance-20261221/private
It checks every file in that folder and prints one line per file with ids only. Fix your own file until its line says OK. If the difficulty checks fail, change the conversation and the questions; do not pad turns or add notes just to pass. Other files in that folder are not yours: do not open or change them.

Do not read, search or list anything else: no other file in the repository, no benchmark or public dialogue dataset, no memory tools, no web. Do not imitate any public conversation dataset or memory benchmark. Everything is fictional; no real people. Do not use git. You may write a script to count and check your own file, but not to generate conversation or questions.

Your final message: the file path, the number of turns and questions, and whether the check says OK. Do not quote any turn or question.
```

## 状态

- 2026-12-21：规格写好，开始出题。
- 2026-12-21：8 个库出完，都移进了保管目录，`private/` 已清空。全部通过格式和四项难度检查，不同库没有重名。共 2,796 轮、368 道可答题、32 道空题；按共有的词能直接挑中证据的题 58 道（16%）。出题的是 8 个互相隔离的 Claude Fable 5.2 子代理，每个只读了写法说明。保管人没有读对话和问题的原文。
- 盲标照 [任务书](GEMINI-LABEL.md) 做，合并和裁决用 [blind.py](blind.py)。

- 2026-12-21：和 28 个训练侧的库查重（`overlap.py`）：人名 0，连续字词重合 0。
- 2026-12-21：盲标交回（Gemini 新会话的隔离子代理）。400 题里证据完全一致 346（含 32 道空题两边都判空）、部分一致 54、没有完全不同的。54 道里 45 道是盲标人多标了轮，其中 42 道多标的是出题人标成 `near` 的轮，38 道集中在两个中文聊天库。
- 2026-12-21：用户裁决：**两边标的都算证据**。`blind.py settle` 把每题的证据取成两边的并集，并入证据的轮从 `near` 里去掉；47 道题的证据因此变多。出题人的原稿和盲标结果留在保管目录的 `author/`、`labels/`，仓库里的盲标副本已删。合并后 `zh-chat-81/q07` 的 `near` 只剩 3 条、`zh-chat-82/q29` 的证据有 5 条，超出写法说明的数目，不影响计分，其余检查照过。
- 2026-12-21：**封存。** 还没用过。判线在候选冻结前登记到 `plan.json`。

封存时各文件的 SHA-256 前 12 位（括号里是出题完成时的原稿）：

| 库 | SHA-256 前 12 位 |
|---|---|
| `zh-chat-81` | `9c3b3243db8e`（`59995fdc222f`） |
| `zh-chat-82` | `6a24656415b3`（`d127faa14a70`） |
| `en-chat-81` | `f0aba7f4d580`（`fa03e9fb4fc6`） |
| `en-chat-82` | `5b8c37141dbc`（`e392965ded6f`） |
| `zh-assistant-81` | `f745d60fe189`（`45e3106abdf1`） |
| `zh-assistant-82` | `1cd6dde3db54`（`d8e3e4aad6dd`） |
| `en-assistant-81` | `ec3049b3b2cf`（`381caa7d5421`） |
| `en-assistant-82` | `09bbcba76e06`（`283915433236`） |
