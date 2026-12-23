"""Does the judge tell the fact of the right day once it knows the date? 24 made-up groups: one question with a relative day, the fact
that holds on that day, one of the same matter on another day. Three wordings of the question; shipped adapter and T1.
    (WSL) bash ../push-20261222/run.sh ../dates-20261222/dates.py [report]    scores go to ../push-20261222/work/"""
import json, sys
from pathlib import Path
P = Path(__file__).resolve().parents[1] / "push-20261222"; sys.path.insert(0, str(P))
T = "今天是2026年12月22日，星期二。"; E = "Today is Tuesday, December 22, 2026. "
G = [  # question, the relative words, what they come to, the right fact, the other one
("明天去公司要带门禁卡吗", "明天", "12月23日，周三", "12月23日公司换门禁系统，当天只认实体卡，手机刷不开。", "12月30日公司停电检修，全员在家办公，不用到岗。"),
("后天上午能约老秦开会不", "后天", "12月24日，周四", "老秦12月24日全天在外地出差，电话也不方便接。", "老秦1月6日上午要去总部述职，下午才回来。"),
("周四可以发版吗", "周四", "12月24日", "发版窗口是每周四上午十点到十二点，错过就等下一周。", "每周五不许发版，紧急修复要找值班经理批。"),
("周五发版行不行", "周五", "12月25日", "每周五不许发版，紧急修复要找值班经理批。", "发版窗口是每周四上午十点到十二点，错过就等下一周。"),
("今天食堂有什么吃的", "今天", "12月22日，周二", "公司食堂周二是面食日，只开三楼的窗口。", "公司食堂周五供应火锅，要提前一天登记。"),
("下周一我得几点到", "下周一", "12月28日", "12月28日客户来参观，八点半前全员到岗，穿正装。", "1月15日年会彩排，下午两点在一楼集合。"),
("这周六健身房开门吗", "这周六", "12月26日", "小区健身房12月26日到28日换器材，关门三天。", "小区健身房元旦当天只开到下午四点。"),
("明晚有空一起吃饭不", "明晚", "12月23日晚上，周三", "我每周三晚上七点到九点有日语课，不能请假。", "我每周日晚上要给爸妈打视频电话。"),
("月底前房租要交多少", "月底前", "12月31日前", "12月的房租涨到4800，31日之前转给新房东的账户。", "明年6月起房租按5200算，合同到时候重签。"),
("明年一月的机票订了没", "明年一月", "2027年1月", "2027年1月9日飞成都的机票已经订好，早上七点四十起飞。", "2026年10月去成都是坐高铁去的，没买机票。"),
("大后天快递能送到吗", "大后天", "12月25日，周五", "圣诞节12月25日快递停收停送，26日恢复。", "春节期间快递从2月4日停到2月12日。"),
("今晚要不要关服务器", "今晚", "12月22日晚上，周二", "每周二晚上十一点机房例行断网维护，之前要先把服务停掉。", "每月最后一个周日凌晨数据库做全量备份，不能停机。"),
("下周三的周会谁主持", "下周三", "12月30日", "12月30日的周会轮到小吴主持，要先收各组进度。", "12月23日的周会由老郑主持，地点改到四楼。"),
("明天的周会在哪开", "明天", "12月23日，周三", "12月23日的周会由老郑主持，地点改到四楼。", "12月30日的周会轮到小吴主持，要先收各组进度。"),
("昨天那个报警处理了吗", "昨天", "12月21日，周一", "12月21日磁盘报警是日志没轮转，已经清掉并加了定时任务。", "12月3日的内存报警是导出任务泄漏，换了流式写法。"),
("上周五定的方案是哪个", "上周五", "12月18日", "12月18日评审定下用方案乙，先做只读接口，写接口放到二期。", "11月27日评审先选了方案甲，留作备选。"),
("Can I push to main tomorrow", "tomorrow", "Wednesday, December 23", "Main is frozen on December 23 for the audit; nothing merges that day.", "Main is frozen from January 11 to 13 for the migration."),
("Is the office open on Friday", "Friday", "December 25", "The office is closed on December 25 and the doors do not take badges.", "The office closes at three on December 31."),
("Who is on call tonight", "tonight", "Tuesday, December 22", "Tuesday nights are covered by Priya; page her through the ops channel.", "Friday nights are covered by Marcus, who answers the phone only."),
("What do I need to bring next Monday", "next Monday", "December 28", "The site visit is on December 28: bring steel-toe boots and the signed waiver.", "The training day on January 18 needs a laptop with admin rights."),
("Can we meet the day after tomorrow", "the day after tomorrow", "Thursday, December 24", "I am travelling on December 24 and offline until the evening.", "I am at a conference from February 2 to 4."),
("Did last night's backup finish", "last night", "Monday night, December 21", "The backup of December 21 stopped at 60% because the disk was full.", "The backup of November 30 ran twice and the copy was deleted."),
("How much is the rent this month", "this month", "December 2026", "The rent for December 2026 is 1,950 because the parking spot is included.", "From July 2027 the rent goes up to 2,100."),
("Do I have class on Wednesday evening", "Wednesday evening", "December 23", "Pottery class runs every Wednesday from six to eight in the evening.", "Swimming is on Saturday mornings at nine."),
]
def ask(q, words, day, zh):
    assert q.count(words) == 1, q
    return dict(plain=q, today=(T if zh else E) + q, resolved=q.replace(words, f"{words}（{day}）" if zh else f"{words} ({day})"))
def rows():
    for n, (q, words, day, yes, no) in enumerate(G):
        for way, text in ask(q, words, day, n < 16).items():
            for y, doc in ((1, yes), (0, no)): yield n, way, y, text, doc
def report():
    import collections
    R = list(rows()); pairs = list(dict.fromkeys(r[3:] for r in R))
    for name, cut in (("shipped", .10), ("e2", .65)):
        s = dict(zip(pairs, json.loads((P / f"work/scores-dates-{name}.json").read_text()), strict=True))
        import math; p = lambda x: 1 / (1 + math.exp(-(.5502 * x - 2.1772 + 2.3547 / 2)))  # judged_recall.probability, halfway between closest and not
        for way in ("plain", "today", "resolved"):
            yes = {n: s[q, d] for n, w, y, q, d in R if w == way and y}; no = {n: s[q, d] for n, w, y, q, d in R if w == way and not y}
            print(f"{name:8}{way:9} right day read higher {sum(yes[n] > no[n] for n in yes)}/24 | gap median {sorted(yes[n] - no[n] for n in yes)[12]:.2f} | yes above cut (raw) {sum(p(v) >= cut for v in yes.values())} | other day above cut {sum(p(v) >= cut for v in no.values())}")
if __name__ == "__main__":
    if sys.argv[1:] == ["report"]: report(); sys.exit()
    import read
    read.pairs = lambda which: list(dict.fromkeys(r[3:] for r in rows())); read.main("dates", "shipped", f"e2={P}/work/T1/e2/instinct.safetensors")
