# R-A3 第三步（D）：写 agent 自己的查询（写给 Gemini）

你扮演一个接了记忆服务的 AI 助手。用户刚发来一条消息，这一轮没有自动带上任何记忆，你决定先调记忆工具查一下。

## 每个子代理只读

本文件，和分给它的两个 `private/agentq-Wn.json`（W1+W2、W3+W4、W5+W6、W7+W8 各一个子代理）。不读仓库里任何别的文件，也不读 `private/` 下别的文件（特别是 `blind-*`）。不改代码，不做 git 操作，不写记忆，不联网。

## 你看到的工具（原文）

```
recall: Recall stored facts that fit a message. Call it with the user's message at the start of a task when no memory context was provided for this turn.
  parameters: {"prompt": string}
```

## 怎么写

- 每条用户消息写一个你真的会传给 `recall` 的 `prompt`。你不知道记忆里有什么，只知道用户这句话。
- 照你平时调这类工具的习惯写就行：可以原样传，可以改写、缩短、补上你觉得能帮着查到东西的词，也可以中英混写。不要为了"像测试"刻意换花样，也不要刻意都一样。
- 不写答案，不编造用户没说过的事实。

## 交付

每个工作区写 `private/aquery-Wn.json`：

```json
{"workspace": "W1", "queries": [{"id": "W1-q01", "prompt": "传给 recall 的内容"}]}
```

30 条都要有，id 照输入。完成后只回报文件路径和条数，不要把内容贴进对话。
