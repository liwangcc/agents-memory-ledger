# R-A3 第一步：设计工作区（写给 Gemini）

2026-12-18 · 规格见同目录 [PLAN.md](PLAN.md)

## 要你做什么

派 8 个互相隔离的子代理，一个子代理设计一个工作区（W1–W8，领域和语言见 PLAN.md 第 1 节的表）。每个子代理写一个文件 `private/design-Wn.json`。

## 每个子代理只读这些

1. 本文件
2. 同目录 `PLAN.md`
3. `training/recall/labeling-standard-20261214.md`
4. `training/recall/labeling-standard-addendum-20261218.md`（两者冲突以补充为准）

不读仓库里任何别的文件：训练数据、写手说明、别的验收集和结果都不许看，也不读 `private/` 下别的工作区。不改代码，不做 git 操作，不写记忆，不联网。标准和补充里的例子只是示意，名字和句子都不许用。

## 文件格式

UTF-8 JSON，一个对象：

```json
{
 "workspace": "W1",
 "lang": "zh",
 "persona": "提问人的人物简介：这个人是谁、在做什么、平时怎么说话（3-6 句）",
 "facts": [
  {"id": "W1-f01", "kind": "rule", "content": "一句话事实"}
 ],
 "cards": [
  {"id": "W1-q01", "cat": "T", "tag": "condition", "lang": "zh", "form": "task",
   "situation": "用户那一侧要做什么、想知道什么",
   "yes": ["W1-f03"], "decoys": ["W1-f41"], "unsure": [], "why": "一句可检查的理由"}
 ]
}
```

- `lang`：中文区 `zh`，英文区 `en`。
- `facts`：60 条，id 从 `Wn-f01` 到 `Wn-f60`。`kind` 只能是 `rule`（20）、`fact`（15）、`pref`（10）、`decoy`（15）。每条一句话，不超过 200 字。
- `cards`：30 张，id 从 `Wn-q01` 到 `Wn-q30`。
  - `cat`：T 10、D 6、M 4、X 4、E 6。
  - `lang`：28 张用本区语言，2 张用另一种语言。
  - `form`：`task`（让 agent 做事）或 `question`（问一件事）。
  - `tag`：没有就写 `null`。可选值和每区最少张数：`condition` 3、`condition-off` 1、`chain` 2、`term` 2、`term-off` 1、`general` 2、`general-off` 1，含义见 PLAN.md 第 1 节。`chain` 必须是 M 类。
  - `yes`：这条遮住了，回答会缺事实或交付会违反约束。E 类为空，M 类 2–3 条，其他有答案的类至少 1 条。
  - `decoys`：看着相关、其实按标准是 NO 的事实。X 类和所有 `-off` 卡至少 1 条。
  - `unsure`：讲理的人会判得不一样的事实（按补充口径，条件未知的规则算 YES，不算这里）。
  - 同一条事实在一张卡里只能出现在一个列表里。

## 写的时候

- `situation` 只写用户那一侧：要做什么、想知道什么、手头有什么。不复述事实，不搬事实里的词。几周后来问的用户记不得当初的原话，提问人只看得到 `situation`，看不到事实。
- 干扰事实要和目标在对象、条件、时间上有实质区别：另一个人的同类安排、失效的旧规定、条件没满足的规则、同名的另一样东西、同一对象的另一项属性。
- 每张卡写完问自己：agent 拿到 `yes` 里的每一条，回答会不会不一样？拿到 `decoys` 里的，会不会一样？
- 全部虚构，不用真实的人名、机构和品牌。

## 交付

8 个文件写完后，只回报：每个文件的路径和条数（facts、cards）。不要把内容贴进对话。
