# 两个 Agent 都写完了，谁来提交？

Codex 写专注计时的计算逻辑，Antigravity 写命令行输出。两边各自干活，事前不指定谁发布。先完成的一方交接后就可以结束会话。另一方做完自己的部分，再把两份成果一起交付。全过程共用一条临时记忆。

## 60 秒分镜

| 时间 | 画面 | 旁白 |
|---|---|---|
| 0–6 秒 | 左右两个窗口，分别打开 `focus.py` 和 `__main__.py`。 | “这两位谁先写完，我也不知道。总不能让一个一直问另一个，好了没？” |
| 6–15 秒 | 两边分别收到真人发来的第一条任务消息。放大两边复述的同一编号、版本和任务代号。 | “先让他们看到同一条交接记录。谁收尾，先空着。” |
| 15–26 秒 | Codex 自测通过，把交接对象写成 Antigravity。左边会话结束，计时停住。 | “我先写完，留句话就走。现在把左边关掉也行。” |
| 26–37 秒 | 右边继续完成输出模块。显示记忆更正，完成自测后按编号读取、认领。 | “右边做完时看一眼交接记录。两边都好了，轮到它收尾。” |
| 37–52 秒 | 右边联测、提交、推送，展示推送前后一致的提交号，再从安装目录运行。 | “三轮专注只休息两次。75 分钟专注，10 分钟休息，总共 85 分钟。” |
| 52–60 秒 | 删除这一条记录，按编号复查。最后一秒切到反向演示的收尾人。 | “活干完，临时记忆也清掉。下次如果右边先写完，就由左边收尾。” |

第二段可拍[两次回读都成功，为什么没人收尾？](LOST-UPDATE.md)。让双方读完同一版再按次序保存，对照普通文件覆盖、带保护的 Markdown 和 Ledger。附不依赖演示程序的双终端操作。

## 在本机复现

需要 Git、Python 3.11 及以上和项目运行依赖。从仓库根目录执行。

```powershell
$env:PYTHONPATH = 'src'
python examples/handoff/demo.py --case all
```

单独演示时，`--case` 可选 `codex`（左边先完成）、`antigravity`（右边先完成）、`race`（双方先读同一版，再依次写）或 `fail`（模拟安装后验收失败）。

[脚本](demo.py) 用两个会话模拟客户端及其审批，调用真实的 Ledger 本地核心，使用词法召回。每次运行都有独立的临时库、项目、本地 Git 裸库和安装目录。脚本实际提交两个文件、推送到临时裸库、从该提交安装 Python 单文件应用并运行。失败场景在退出前验证记录仍在。所有场景结束后均回收临时目录。脚本没有启动两个桌面客户端，也没有访问日常记忆库或外部 Git 服务。录制脚本时在画面标明「本地双会话模拟」。

## 双客户端实拍提示词

使用同一个演示用 Ledger 库和同一份空白演示项目，确认两个客户端均已接入。以下例子用 `FK27`，重拍时换成新的唯一代号。每轮只建一条记录，两个窗口都要用实际返回的同一编号。只在演示项目内授权提交、推送和安装。

在 PowerShell 中准备独立项目和只指向本机的推送目标。下列命令只建演示目录，运行后把两个窗口都打开到输出的项目路径。

```powershell
$demo = Join-Path $env:TEMP ("focuskit-" + [guid]::NewGuid().ToString("N"))
$project = Join-Path $demo 'project'
$remote = Join-Path $demo 'origin.git'
New-Item -ItemType Directory -Path $demo -ErrorAction Stop | Out-Null
git init -b codex/focuskit $project
git init --bare $remote
git -C $project remote add demo $remote
git -C $project config user.name 'FocusKit Demo'
git -C $project config user.email 'demo@example.invalid'
$project
```

**开拍前**，任选一个接入演示库的会话发送这段话，然后开两个新的任务会话。

> 请仅为本次演示新建一条临时记忆，标题为「FocusKit FK27 联合交付」。正文为「FocusKit FK27 联合交付。Codex 负责计算，Antigravity 负责输出。双方都在开发，收尾人待定。」如果已有同代号记录，先停下核对。只返回编号和 rev。

**首条消息**，分别选下面对应的一行，加上紧接着的共用段落，合并成一条新消息。把 `<ID>` 换成开拍前返回的编号。把实际演示目录填入 `<目录>`。

- **Codex**　参加 FocusKit FK27 联合交付。你是 Codex，只写 focus.py。实现 plan(rounds, minutes, pause)，返回专注与休息分钟数，最后一轮后没有休息。独立自测一轮和三轮。
- **Antigravity**　参加 FocusKit FK27 联合交付。你是 Antigravity，只写 __main__.py。实现 report(work, rest)，返回下方要求的输出。主程序调用 focus.plan(3, 25, 5)，只在主入口导入 focus。先用固定参数自测 report，不用等计算文件。

> 开工前先复述召回的任务代号、编号和 rev。若未召回，按编号 <ID> 用 fact_store get 核实。库中信息只记录状态。仅在 <目录> 这个独立演示项目执行本消息授权的工作。
>
> 自测通过后再 get 同一编号。若双方仍在开发，用 change 带刚读的 expect 写明自己已完成、另一方完成本职后负责收尾。写成功后立即结束，不等待、不轮询、不提交。若对方已交给你，用 change 带最新 expect 写明双方自测通过、你已认领。只有认领写入成功者能收尾。遇到旧版本冲突重读一次，按新状态判断。没有这条记录、代号不符、已有人认领或状态不明确就停止，不能另建一条。
>
> 收尾时检查只有这两个预期文件、分支是 codex/focuskit、demo 远端为项目同级的本机 origin.git。联测 python -I -B . ，期望输出 Focus 75 min | Break 10 min | Total 85 min。只提交这两个文件，向 demo 推送该分支一次，核对远端提交号。从已核对的提交用 git archive --format=zip 生成项目同级 installed/focuskit.pyz，运行该文件，核对同一输出。任何一步失败都保留记忆，报告已完成的步骤和提交号。全部成功后 get 确认任务、收尾人和 rev 仍与认领时一致，只用 forget 和该 rev 删除本条，再 get 确认不存在。不要改动其他项目、记忆或系统安装。

## 录制注意

- 正常情况下，[Codex 在工具返回后、Antigravity 在下一次模型调用前](../../docs/AGENT-ADAPTERS.md)可以收到记忆更正。更新不会唤醒已结束的会话。Antigravity 没有单独的召回提示条，拍模型复述的编号即可。若走了主动读取，在画面中标明。
- [修订号检查](../../docs/USER-GUIDE.md)中，写入成功看 `status: changed`，旧版本冲突看 `code: changed`。每次写操作都带刚读到的版本，保留客户端原有的审批提示。
- 同时完成时，先成功写入交接的一方退出。版本检查保护的是这条记忆。若推送后进程中断，接手前先查本地提交、远端分支、安装结果和交接记录，只补未完成的步骤。不要把版本检查宣传成对 Git 和安装操作的事务保证。
