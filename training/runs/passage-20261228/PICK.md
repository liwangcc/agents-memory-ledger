# 段落这条线怎么试（2026-12-28 写死，一段都还没有读过）

## 一、任务书 P1 到 P6，原文

> P1. Which facts. In a message of three sentences and more: the facts that a rare keyword in one of its sentences points to and that main did NOT give, read by main or not; at most two a message, the rarer word first, then the closer sentence. A credential's or a private fact's own rules stay as they are.
>
> P2. Which text. Fixed now, before any reading: the sentence that holds the word (the baseline), and four passages: from that sentence on, or from the one before it, up to 150 or up to 300 characters, whole sentences only, never past the message's end.
>
> P3. Read them with the shipped adapter by the product's own reader on the 3080. The fact is fed as the product feeds it, its title first among the keywords (mix_hard.doc). read2.py (training/runs/routes-20261227/lex/ on exam-train) shows how words and fits are had from a store the product itself wrote. First re-read 200 recorded pairs: the largest difference from the record should be about 0.2 to 0.4; at 1 or more another text was fed, find out which.
>
> P4. The decision, tried on recordings (lim/rec/e0 on the 3080: LoCoMo whole, the other dev sets): what main gives stays; a passage's fact is added where it passes. Tried: the threshold of the whole message (.10) or of a sentence (.40), never counted as the closest, FAR_BEHIND as it is, names as they are checked today, and a least logit of none, 0, 1, 1.5 or 2.
>
> P5. Choose text and decision on one half of the messages (pick_hard.halves for the old sets, the picking banks for the new ones), by right gained minus half of wrong gained, with every set, LoCoMo single hop and two hops each by itself, bound as in PICK.md of exam-20261228 section 2. Then report the other half once, set by set, with intervals (topics drawn again 2,000 times), beside the baseline (the sentence alone under the same decision). Give the pairs added a message.
>
> P6. What counts as success: on the half not chosen on, right goes up with a 95% interval that excludes 0 on all sets together, no set has right surely less or wrong surely more, and the passage beats the sentence alone. That earns it a product branch in the next run. It is not a pass.

稀有词的意思，任务书的原文：

> rare keyword: a word of a fact's title or keywords that at most 3 facts of the store carry (RARE_DF in routes.py of branch coarse-routes; bits() there says what a word is).

## 二、原文没写细的，在这里定死

1. **稀有词**照上面的原文：标题和关键词用 `routes.bits` 切出来的词（英文、数字按词，中文按两个字一对），库里标题或关键词带它的事实至多 3 条。注意它和 `coarse-routes` 的代码不是一回事：那里要**整个**关键词出现在消息里，这里一个词就够。
2. **哪一句**：带着这条事实最稀有的词的那些句子里，和事实余弦最高的那一句。**先读哪条事实**：词稀有的先（库里带它的事实少的），一样稀有的，那一句和事实余弦高的先。每条消息至多两条。
3. **main 没给**：照录音离线重算没有给（`replay.given`，动手时再查也算上），录音里产品当时真给的（含第二跳）也不算「没给」。
4. **句子**：产品的 `pieces.split`，切的是产品加注过日期的那份文字（日子照题里写的，没写的照录音那天）。
5. **段落**：几句连着拼，拼法和产品「两句连读」一样（前一句末尾是英文字符就加空格）。长度按拼好的字符数算。从前一句起的，前一句和这一句加起来已经超长，或者它就是第一句，就从这一句起。一段至少有这一句，哪怕它自己就超长。四种段落里和这一句一模一样的，照样算那种段落的读数，不另读。
6. **不值得问的不问**：句子或段落过不了产品的 `_asks`（寒暄、太短），这种读法就什么都不给；main 整条都没读的消息不碰。产品不许召回的事实（`_recallable`）不进候选。
7. **怎么算给**：概率用 `judged_recall.probability`，「离得最近」一律当不是；`words` 用读的那段文字算；姓名用读的那段文字查，读分到 3 就不查；读分比 main 整条消息里最好的低 5 分以上又低于 0，不给；加进来以后不超过 7 条。main 自己给的一条不动。
8. **门槛的格子**：2 种门槛 × 5 种最低读分，一共 10 种，配 5 种文字。门槛 .40 本身就要读到 2.2，所以它配哪种最低读分都一样。

## 三、怎么挑、怎么看

- **挑的那半**：老题按 `pick_hard.halves` 分的 0 那半，新题挑门槛的库（`pick`）。**看的那半**：剩下的。只看一次。
- **只在四种段落里挑**（配 10 种门槛，40 套）：给对多的 − 一半的给错多的，最大的取；一样大取给错少的。句子是对照，不参加挑。挑的那半上要是句子配某种门槛反而更好，照实写出来。
- **每份题都要守线**（`../exam-20261228/PICK.md` 第二节）：给错多了不许超过 1 条或该给条数的 3%（取大的）；LoCoMo 单跳、两跳各自不许超过 1 条或 main 在那一份上给错条数的 3%；给错不许明显变多（95% 区间不含 0）。给对只会多，不会少。条数都按挑的那半算。
- 没有一套守得住，就没有挑中的；取超出最少的那套看另一半，写明是不合格的。
- **看的那半报**：每份题、新题合起来、老题合起来、全部合起来，给对给错带区间（按话题成组重抽 2,000 次），旁边放同一种门槛的句子；每条消息多读几个 pair（三句以上的消息、全部消息各算一个平均数；main 已经读过的同一个 pair 不算多）。
- **「段落比句子强」**：看的那半上，（给对 − 一半的给错）比句子多；配对差的 95% 区间一起报，区间含 0 就写「多，但说不准」。

P6 三条全中才算成，成了也只是下一轮去写产品分支的入场券。
