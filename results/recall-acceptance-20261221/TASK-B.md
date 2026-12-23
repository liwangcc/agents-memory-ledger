# R-A4 第二步（B）：给事实写标题和关键词（写给 Gemini）

你扮演一个正在用记忆工具的 agent：用户说过的事要存进记忆，存的时候要给每条事实写标题和关键词。

这件事在做第一步（设计）的那个会话之外另开一个新会话做，派 2 个互相隔离的子代理。

## 每个子代理只读

本文件，和分给它的两个 `results/recall-acceptance-20261221/private/saver-Wn.json`（W1+W2、W3+W4 各一个子代理）。不读仓库里任何别的文件，也不读 `results/recall-acceptance-20261221/private/` 下别的文件。不改代码，不做 git 操作，不写记忆，不联网。

## 工具说明里关于标题和关键词的原话（照这个写）

> title: Required for add: short label (<=40 chars; 1st of 12 keywords).
>
> keywords: 3-8 phrases not in text (<=40 chars each): 2-3 tasks where it applies; match user's habits, not stiff jargon or ambiguous words.
>
> Keywords help find the fact and are stored separately from its text. Among them, name 2-3 tasks where the fact applies, as the user would ask for them: for 'Commit messages are written in English', 'commit this change' and 'open a pull request'. A message about such a task rarely holds the fact's own words. Favor the user's own phrasing and habits for triggering this fact (in their language), rather than stiff technical descriptions or error codes they wouldn't say. Avoid bare words with another common meaning (e.g. 'token' as auth vs. LLM token). Each keyword is at most 40 characters (longer is rejected); at most 12 are kept including title (extras are reported in keywords_dropped).

## 交付

每个工作区写一个 `results/recall-acceptance-20261221/private/keys-Wn.json`：

```json
{"workspace": "W1", "facts": [{"id": "W1-f17", "title": "≤40 字符", "keywords": ["3 到 8 个", "每个 ≤40 字符"]}]}
```

60 条事实都要有（这一份的事实比较长，有的是好几句话；标题和关键词照样只为这一条写），一条一个对象，id 照输入。每条只看它自己，不要参考同区别的事实怎么写。完成后只回报文件路径和条数，不要把内容贴进对话。
