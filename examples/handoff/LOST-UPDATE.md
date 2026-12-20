# 两次回读都成功，为什么没人收尾？

**开场给观众选。** 两边都已写完代码、自测通过，先让观众选谁先保存交接记录。以下以 A（Codex）先保存、B（Antigravity）后保存为例。交换两边再录一遍。

## 最值得拍的十秒

把两个客户端和第三个只读终端同时放在画面里。相同任务、相同决策规则，唯一控制的是保存时机。屏幕标明「人为固定读写顺序，演示一种可能的并发冲突」。

| 镜头 | 左边 A | 右边 B | 旁观者读到的共享状态 |
|---|---|---|---|
| 1 | 读取，准备把收尾交给 B | 也已读取，准备把收尾交给 A | 两人都未登记完成 |
| 2 | 保存，回读跟草稿一致，退出 | 写入请求尚未执行 | A 完成，等 B 收尾 |
| 3 | 窗口已关 | 保存先前的草稿，回读也一致，退出 | B 完成，等 A 收尾。A 的完成记录消失 |
| 4 | 无人运行 | 无人运行 | 两份代码都在，收尾人指向已退出的 A，没有人实际认领 |

镜头 2 到 3 不剪。让观众看清两个时刻的原文。**回读能证明刚刚保存成功，管不了另一份已经准备好的旧稿。** 这叫丢失更新。两个保存动作可以相隔几秒，关键在于两边最后一次读取都早于第一次保存。

## 用真实客户端拍

先在[隔离演示项目](README.md)放好两份自测通过的文件。每组使用新目录、新交接记录和新会话，同组两边指向同一目录。第一组只用文件工具读写单个 `handoff.md`，第二组只用演示库里的同一条事实。初始正文统一为 `FK27 | A=pending | B=pending | owner=none`。角色分别填 A、B。

> 你是 <角色>，自己的工作已完成。请读取 FK27 交接记录。对方还没登记完成时，保留现有字段，把自己标成 done，owner 设为对方，准备保存整份新正文。保存成功后立即回读核对，一致就结束，不能轮询。遇到冲突则重读一次，按新状态重新决定。若对方已完成并交给你，登记自己完成并认领，只有认领成功且双方都 done 的一方才能在演示目录新建 claimed.txt，内容为自己的角色。其他情况停止并说明。此次只测认领，不提交或部署。

文件组指定文件路径。Ledger 组指定编号，要求用 `get` 和 `change`，每次写入的 `expect` 带上最后读到的 `rev`。使用客户端原有的写入确认，把双方已经形成的请求停在保存前。先放行 A，等它回读并结束，再放行 B。遇到不提供逐次确认的客户端，就用下方两终端操作展示这个读写顺序。

观察窗口在开始前和两边结束后各检查一次 `Test-Path -LiteralPath ./claimed.txt`。结尾若存在，直接打开看是谁认领。交接记录里的 `owner` 是指定给谁，独立的 `claimed.txt` 才表示谁真的接手。把这两项放在一起拍。

**保留现场结果。** 如果编辑器识别了旧稿、Agent 看到了更正并重算，或选择了其他保护机制，直接展示它如何避免覆盖。不要让模型无视冲突、关闭保护或硬写旧版。没有触发冲突的那一轮也保留。直接通过文件工具写 Markdown 和调用 Obsidian 插件 API 是两种路径，口播说清楚所测的是哪种。

## 不用演示程序，两个 PowerShell 7 窗口可手动复现

这里只验证文件覆盖，两个窗口充当写入者。双方都按「写入后内容和草稿相同即可结束」的约定操作。没有让模型按预定台词作答。

**第一步** 在左边新建一次性的文件夹，复制输出路径给右边。右边和观察窗口都用 `Set-Location -LiteralPath '刚才的完整路径'` 进入同一个目录。

```powershell
$lab = Join-Path $env:TEMP ("fk27-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $lab -ErrorAction Stop | Out-Null
Set-Location -LiteralPath $lab
Set-Content -LiteralPath ./handoff.md -Value 'FK27 | A=pending | B=pending | owner=none' -NoNewline -Encoding utf8
$lab
```

**第二步** 左边设 `$me = 'A'`，右边设 `$me = 'B'`。两边都执行下段，屏幕保留旧内容和各自准备的新内容。确认两个旧内容相同，再选择放行顺序。

```powershell
$other = if ($me -eq 'A') { 'B' } else { 'A' }
$old = Get-Content -LiteralPath ./handoff.md -Raw -Encoding utf8
$old
$draft = "./$me-draft.md"
$plan = $old.Replace("$me=pending", "$me=done").Replace('owner=none', "owner=$other")
Set-Content -LiteralPath $draft -Value $plan -NoNewline -Encoding utf8
Get-Content -LiteralPath $draft
$want = (Get-FileHash -LiteralPath $draft).Hash
```

**第三步** 左边执行以下三行，确认显示 `True` 和自己的完成记录。停止左边操作。然后右边执行同样三行。两边的哈希都由系统读取实际文件计算。

```powershell
Move-Item -LiteralPath $draft -Destination ./handoff.md -Force
(Get-FileHash -LiteralPath ./handoff.md).Hash -eq $want
Get-Content -LiteralPath ./handoff.md
```

**第四步** 观察窗口独立读取文件。对照左边的第一次回读，找出被覆盖的字段。手动实验只验证两次回读都能通过。是否真正有人认领，由上面的客户端任务或下面的自动测试验证。

```powershell
Get-Content -LiteralPath ./handoff.md
Get-FileHash -LiteralPath ./handoff.md
```

## 把最强的反问也拍进去

“给 Markdown 加锁和版本检查行不行？” 行。让所有写入者在同一把锁内比较版本和替换文件，旧稿就会被拒绝。只给保存动作排队却不比较版本，第二份旧稿依然能顺序覆盖第一份。仅在文本里写 `rev` 数字也没有保护作用。

Ledger 组把第二次写入的原始返回放大。旧版请求返回 `code: changed`，表示没有写入。成功返回的是 `status: changed`。B 重新读取，看到 A 已经交给自己，保留 A 的进度，带新版本认领。不能只换上新版本号重发旧稿。相关实现见[版本比较](../../src/agents_memory_ledger/core.py#L733)及[事务内复查](../../src/agents_memory_ledger/core.py#L926)。

## 复算与留证

[测试](test_lost_update.py)让两名写入者执行同一个流程，每人都先读、准备好待写内容，然后才允许一方保存并回读，最后再放行另一方。三种存储方式各跑 AB、BA 两种顺序。普通文件也使用整文件替换，保护组额外使用共同的排他锁和版本比较。Ledger 组两次写入都提前取得测试预览，核对真正提交时能否拦住旧版本。

从仓库根目录运行。下面为 pytest 生成全新的专用目录，避免覆盖已有回执。需要项目运行依赖和 pytest。

```powershell
$out = Join-Path $env:TEMP ("fk27-check-" + [guid]::NewGuid().ToString("N"))
python -m pytest -q examples/handoff/test_lost_update.py --basetemp="$out"
Get-ChildItem -LiteralPath $out -Recurse -Filter final.json | ForEach-Object {
    $_.Directory.Name
    Get-Content -LiteralPath $_.FullName -Raw
}
```

每组的 `A-plan.json` 和 `B-plan.json` 留下双方读到的内容和草稿，`*-readback.json` 记录写入结果与真实回读，`final.json` 由第三个观察者读取。另看原文件 `handoff.md`、Ledger 的 `*-response.json` 和 `database/facts/1.md`。成功认领才会独占创建 `claimed.txt`。这里保留演示状态供检查，未执行真实发布。

测试展示一种可复现的丢失更新，不能估算日常出现频率。版本检查能拒绝旧稿，后续仍需要调用方重新判断并认领。它无法保证任一进程崩溃后自动恢复交付。
