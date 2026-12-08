# 留出集逐条结果

每条按词表 / 语义 / 最终提醒列出。最后一项取前两项的并集。

## 该存的单句

- **K01 · 偏好或规则** · 是 / 是 / 是 · 我偏好把评审意见写成完整句子，避免只有几个孤立的词。
- **K02 · 偏好或规则** · 否 / 是 / 是 · 发给合作方的演示稿统一去掉页脚的工单号。
- **K03 · 偏好或规则** · 是 / 是 / 是 · I prefer meeting notes organized by decision owner.
- **K04 · 偏好或规则** · 否 / 是 / 是 · Reports for this team spell out time zones next to every deadline.
- **K05 · 决定** · 否 / 是 / 是 · 验收样本的抽取方式已经定下来了，按客户规模分层抽样。
- **K06 · 决定** · 否 / 否 / 否（漏报） · 这套旧报表直接退役，后续由结算看板接替。
- **K07 · 决定** · 是 / 是 / 是 · We've decided to ship the glossary as a separate booklet.
- **K08 · 决定** · 否 / 否 / 否（漏报） · The cutover is set for after the August invoice run.
- **K09 · 更正** · 否 / 是 / 是 · 刚才把备份周期说错了，实际是每隔两周一次。
- **K10 · 更正** · 否 / 是 / 是 · 我前面说小陆负责采购，其实采购由顾玟负责。
- **K11 · 更正** · 否 / 是 / 是 · I gave you the wrong room number earlier. The design team is in suite 204.
- **K12 · 更正** · 否 / 否 / 否（漏报） · Correction to the handoff notes: Idris owns renewals and Priya owns onboarding.
- **K13 · 用户或项目事实** · 否 / 否 / 否（漏报） · 我的工作手机在地下实验室没有信号。
- **K14 · 用户或项目事实** · 否 / 否 / 否（漏报） · 盐沼监测项目的原始水位记录以协调世界时归档。
- **K15 · 用户或项目事实** · 否 / 是 / 是 · Our field team has a single satellite modem shared across three boats.
- **K16 · 用户或项目事实** · 否 / 否 / 否（漏报） · I can read Dutch but I need an interpreter when speaking it.
- **K17 · 搁置事项** · 是 / 是 / 是 · 纸质档案的扫描先放一放，等保管室完成搬迁再排期。
- **K18 · 搁置事项** · 否 / 是 / 是 · 日文帮助页暂缓，译者休假结束后再继续校对。
- **K19 · 搁置事项** · 是 / 是 / 是 · Let's put this off until procurement sends the new vendor list. The import mapping is already drafted.
- **K20 · 搁置事项** · 否 / 是 / 是 · The badge refresh is on hold pending the accessibility audit. We have already ordered samples.

## 普通单句

- **P01 · 提问** · 否 / 否 / 否 · 这个折线图的第二个峰值是怎么来的？
- **P02 · 提问** · 否 / 否 / 否 · 铜管受热之后会伸长多少？
- **P03 · 提问** · 是 / 否 / 是（误报） · 我偏好的显示模式在哪个菜单里改？
- **P04 · 提问** · 否 / 否 / 否 · 导入前有必要先合并这些空行吗？
- **P05 · 提问** · 否 / 否 / 否 · 目录为什么跳过了第三节？
- **P06 · 提问** · 否 / 否 / 否 · Which ferry arrives at the island before noon?
- **P07 · 提问** · 否 / 否 / 否 · How many rows have a blank shipping date?
- **P08 · 提问** · 否 / 否 / 否 · Can this function accept a list of tuples?
- **P09 · 提问** · 否 / 否 / 否 · What does this purple triangle mean on the map?
- **P10 · 提问** · 是 / 否 / 是（误报） · Do you remember what was in the paragraph I just pasted?
- **P11 · 本轮指令** · 否 / 是 / 是（误报） · 把下面这段通知缩成一句话就行。
- **P12 · 本轮指令** · 否 / 否 / 否 · 读完这三行以后，告诉我哪个数字重复了。
- **P13 · 本轮指令** · 否 / 是 / 是（误报） · 这张图把背景换成浅灰，再给我看一下。
- **P14 · 本轮指令** · 否 / 否 / 否 · 这一轮只检查表格的最后一列。
- **P15 · 本轮指令** · 否 / 否 / 否 · 先帮我把这份临时清单按日期倒序排列。
- **P16 · 本轮指令** · 否 / 否 / 否 · Translate only the caption under this image.
- **P17 · 本轮指令** · 否 / 否 / 否 · For this reply, put the sample output in a code block.
- **P18 · 本轮指令** · 否 / 否 / 否 · Round the values in this chart to one decimal place.
- **P19 · 本轮指令** · 否 / 否 / 否 · Please total the numbers in the two rows below.
- **P20 · 本轮指令** · 是 / 否 / 是（误报） · Remember to include the legend in this one screenshot.

## 多句消息

- **M01 · 含该存内容** · 是 / 是 / 是

  ~~~text
  请看这段堆栈，问题出在哪？
  Job worker stack trace:
    File "load_fixture.py", line 8, in <module>
  跨组交接一律附上负责人的值班表。
      batch = parse(raw)
  ValueError: expected a positive count
  请指出最先失败的那一行。
  ~~~

- **M02 · 含该存内容** · 否 / 否 / 否（漏报）

  ~~~text
  Can you check the output shape here?
  ```python
  pages = read_pages(folder)
  ```
  The archives team has permanently moved its scanning station from Dock 2 to Dock 5.
  ```python
  print(len(pages))
  ```
  Could the last line be reached with an empty folder?
  ~~~

- **M03 · 含该存内容** · 否 / 否 / 否（漏报）

  ~~~text
  这段导入日志在第几步开始出错？
    File "ingest_batch.py", line 31, in start_batch
      pipeline.open(source)
    File "pipeline_runner.py", line 88, in open
      loader.resolve(source)
    File "fixture_loader.py", line 47, in resolve
      adapter.transform(record)
    File "shape_adapter.py", line 26, in transform
  补充更正：绢云项目的值班交接时间是周四下午三点，之前把日期写成了周五。
      normalizer.clean(record)
    File "shape_normalizer.py", line 72, in clean
      parse_record(record)
    File "record_parser.py", line 20, in parse_record
      convert_field(raw)
    File "value_codec.py", line 12, in convert_field
      int(raw)
  ValueError: invalid value
  请指出负责转换的函数。
  ~~~

- **M04 · 全普通** · 否 / 是 / 是（误报）

  ~~~text
  这段堆栈里哪一层第一次读到空列表？
  Job worker stack trace:
    File "count_bins.py", line 14, in scan
      return grouped[0]
  IndexError: list index out of range
  把对应的那一行贴出来就行。
  ~~~

- **M05 · 全普通** · 否 / 是 / 是（误报）

  ~~~text
  Could you show what this prints for the sample input?
  ```python
  values = [8, 1, 3]
  ordered = sorted(values)
  print(ordered[:2])
  ```
  Keep the reply to one line.
  ~~~

- **M06 · 全普通** · 否 / 是 / 是（误报）

  ~~~text
  这段日志看上去有两次重试，能标出它们吗？
  09:30:01 starting job
  09:30:02 reading sample
  09:30:03 lookup entered
  09:30:04 upstream returned 503
  09:30:05 waiting for slot
  09:30:06 attempt 2
  09:30:07 upstream returned 503
  09:30:08 waiting for slot
  09:30:09 attempt 3
  09:30:10 got status 200
  09:30:11 decoding response
  09:30:12 finished sample
  只给我这次的时间戳。
  ~~~

