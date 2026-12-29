# 这一轮怎么挑、怎么考（2026-12-28）

## A、先量什么

重训的权重 `mlp-e2` 之前只有离线重放。先照它登记过的门槛走一遍真实产品（开发题全部、R-D4 两部分），再补标、再数。计数口径照 2026-12-28 早上写死的那份：2 算对、0 算错、1 两不算，区间按题组重抽。

## B、门槛重挑（写在第一次搜索之前）

以前的门槛都是拿老标注挑的，老题名单外一律算错，其中一多半其实用得上。这次用补完的标注重挑，两条线用同一套办法：**现役权重**，和 **`mlp-e2` 配它自己的换算折线**。

- **先补标，后搜索**：这个格子里两个权重最多能给出、还没人标过的事实，先全部盲判完，再试第一套门槛。
- **目标**：挑的那一半上的净增长，2 对、0 错、1 两不算，对 main（现役权重配今天的门槛，同一批读数重放）。
- **格子**：`less` −0.5、−0.25、0、0.25、0.5、0.75、1、1.5、2、3；`cut` .05、.07、.085、.10、.12、.15、.20；`piece`、`after` .30 到 .60；`two` .40 到 .70；`beside` .80 到 .95；`act` −0.5 到 1.5；`sure` 2 到 4；`low` −6 到 −1；`far` 四档。比 `pick_hard.py` 的多一档 `cut` .05，`less` 的范围收窄（再低就等于把所有线一起往下拉，没人判过的事实太多）。
- **出发点**：`pick_hard.py` 的 13 个（`less` 超出格子的收到边上），`mlp-e2` 另加它登记的那套；然后只加一次、多抽 150 个，种子 20261228。
- **爬法**：一处一处动，动一处净增长至少多 2 条；爬完以后，挪回 main 的值只少不到 2 条的那几处，一律挪回去。
- **边界**：没有一份题给对肯定变少（95% 区间整个在 0 以下）；有给对事实的消息数没有肯定变少。
- **两半**：老题照 `pick_hard.halves`，需要同一条事实的消息在同一半；新题按库分，照 `plan-local.json`。挑只看一半，另一半每条线看一次。整轮看「另一半」最多 8 次。
- **并排报**：main、现役配新门槛、`mlp-e2` 照登记的、`mlp-e2` 配新门槛。**打平选简单的**：现役配新门槛只是改几个常数，新权重是 38 MB 和一件要照看的东西。两条线在另一半上的差，区间含 0 就算打平。
- R-D4 不拿来挑，走过产品的版本各看一次。

## C、冻结（2026-12-28 13:49 提交，R-D5 上一条都还没有录过）

最多两个候选。对照是 main `8a05142`，同一张 3080、同一天。

| | 候选一：新权重配新门槛 | 候选二：现役权重配新门槛 |
|---|---|---|
| 分支、提交 | `cand-mlp-long-20261228` `f491a5c` | `cand-limits-long-20261228` `d575a5f` |
| 权重 SHA-256 | `993dabe341f1afb4a11065269626eae4c9a550105da0136138b589a8f87068a4`（`mlp-e2`，不入库） | `3947ae4f25ac403316082b3ba9521a5969d6bf2954dc83f7c2701550b91b2fa2`（现役） |
| 短消息（汉字算 2、别的算 1，不超过 60） | `rule-registered.json`：`less` .25、`cut` .12、`piece` .35、`two` .40、`beside` .80、`after` .35、`act` −.5、`sure` 2、`low` −2、`far` (8, 5)；两个加分照旧（2.3547、.5578） | main 今天的，一个不动 |
| 长一些的 | `rule-mlp-line.json`：`less` −1.25、`cut` .15、`piece` .30、`two` .40、`beside` .80、`after` .40、`sure` 1、`low` −4、`far` (8, 5)；「离得最近」加 1.3、「有共同的词」不加 | `rule-e0-line.json`：`less` −1.25、`cut` .07、`piece` .25、`two` .50、`beside` .90、`after` .40、`sure` 1、`low` −4、`far` (8, 5)；加 1.0、不加 |
| 名字（并进第一趟，最多四对） | 短的 .40，长的 .0815 | 都是 .40 |
| 另一半上的净增长（重放，第 6、7 次看） | +70（+34 到 +107），名字再加 +18 | +46（+11 到 +81），名字再加 +10 |
| R-D4 上的净增长（走产品，只看一眼） | +38（+20 到 +59） | −1（−14 到 +12） |
| PrecisionMemBench（main 54/77） | 54/77 | 54/77 |
| 4060 上每条比值的中位数（对 main） | 单句 1.03、1.00、0.98，长消息 1.12、1.08、1.06 | 单句 1.01，长消息 1.12、1.08 |

候选二是对照也是候选：回答「不换权重、只换门槛行不行」，按 B 节的规矩，打平就选它。

### 怎么考（照任务书，一个字不改）

> Commit N's freeze note as training/runs/mlp-20261228/PICK.md BEFORE the first exam message is recorded: at most two candidates with branch, commit, weight hash and limits, and this rule word for word.
> - Main and the candidates on the 3080, the same day, once each, "degraded" messages left out for both. Facts given and not labelled are pooled and judged blind by the part's own labeller before any count.
> - A candidate PASSES BY NET when, on both parts together, the net has an interval wholly above 0; the net is above 0 on each part; right facts and messages with a right fact are not surely fewer; and the median of recall on the 4060 is at most 10% over main.
> - Beside it, as a second verdict: does it also hold the older rule, PrecisionMemBench not below main's score of the same day? If the two verdicts differ, say so in the first lines of the report. The user decides.
> - After the first exam figure is seen no rule, limit or candidate changes. R-D5 is then spent. A near miss is a miss.

补充说明，不改上面的任何一条：

- 标签用封存的、按判断算的那一份；R-D5 的 G 部分有 7 句没标完，本来就不在考卷里。`unsure` 两边都不算。
- 考题的次序：先录 main，两个候选跟着录，三遍都是整卷。计数脚本 `exam5.py`，在考过的 R-D4 上试跑过，区间按话题成组重抽 2,000 次。
- 「耗时的中位数」：开发库 80 问，和 main 轮流各跑，取每条比值的中位数；单句、长消息两半也分开报。

## D、考过了（2026-12-28 13:50 到 14:09 录，14:15 数，只数一次）

- **候选一没过**：净 +36（+16 到 +57），C +8、G +28；给对 +8 −21（−23 到 −3），**肯定变少**。别的几条都守住了：有给对事实的消息 +4 −11（−15 到 0），耗时全部 80 句的中位数 1.07、1.04、0.99，PrecisionMemBench 54/77。**两种判法不一致**：第二条（PrecisionMemBench 不低于 main）过了，第一条（净增长那一套）没过；候选二也是这样。
- **候选二没过**：净 −16（−29 到 −4），C −3、G −13。
- 没有降级的句子；没标过的 51 条先盲标，后数。
- 考完查出录音脚本漏了名字那一块，补好重录的数在 `README.md`，只当旁证，结论不改。

R-D5 用掉了。
