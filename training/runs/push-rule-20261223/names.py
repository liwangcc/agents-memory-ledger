"""What the name check was for: the message names one, the fact is the same thing about another. Pairs by hand, read by ask.py
(speed-20261223) with the shipped adapter; a fact about another must read under OVER_NAMES (3.0), the right one is there to compare.
    python names.py write <sets.json>          python names.py read <sets.json> <readings.npz>"""
import json, sys
from pathlib import Path

# what is asked with {0}; what is stored about {0}; the names it is asked and stored for
ASKED = [
    ("{0}生日快到了，帮我想想送什么", "{0}的生日是 3 月 12 日，喜欢手冲咖啡和黑胶唱片，不吃甜食。", ("小林", "阿杰", "周敏", "王姐")),
    ("把新版本推到{0}上，推完告诉我", "{0} 重启前要先切走流量，九点到十一点不能动，端口是 8090。", ("box-a", "box-b", "gpu-1", "web-02")),
    ("{0}那个仓库的测试怎么跑来着", "{0} 仓库跑测试用 make check，先起本地数据库，单测大约四分钟。", ("ledger-web", "ledger-api", "crawler", "docsite")),
    ("给{0}发个消息，问下合同什么时候能签", "{0}只看微信不看邮件，周三全天开会，说正事先给结论。", ("老陈", "刘洋", "赵工", "Mia")),
    ("{0}跑批的时候老断，看看怎么回事", "{0} 每分钟限 60 次请求，超了会断开十分钟，跑批要并发 4 以内，失败的写进 retry.txt。", ("deepseek", "千问", "gemini", "kimi")),
    ("{0}这个客户的报表今天能出吗", "{0}的报表按自然月算，金额不含税，要 PDF 和表格各一份，发给他们财务。", ("启明", "海纳", "蓝鲸", "北辰")),
    ("when is {0}'s birthday again", "{0}'s birthday is May 3; she likes hiking books and is allergic to nuts.", ("Lena", "Priya", "Joan", "Mei")),
    ("deploy the hotfix to {0} please", "{0} runs Postgres 12 and must be drained before a restart; no deploys on Friday afternoon.", ("staging-eu", "prod-us", "prod-eu", "edge-1")),
    ("draft a reply to {0} about the invoice", "{0} wants invoices in euros with the purchase order number in the subject, and answers only by mail.", ("Acme", "Northwind", "Globex", "Initech")),
    ("what does {0} think of the new layout", "{0} reviews the layouts and wants no drop shadows, 16 px body text and one accent colour.", ("Tom", "Ravi", "Sofia", "Ben")),
]

if __name__ == "__main__":
    how, sets, *more = sys.argv[1:]
    if how == "write":
        facts = {f"{t}/{n}": stored.format(n) for t, (_, stored, names) in enumerate(ASKED) for n in names}
        questions = [dict(key=f"{t}/{n}", q=asked.format(n), gold=[f"{t}/{n}"], ids=[f"{t}/{m}" for m in names]) for t, (asked, _, names) in enumerate(ASKED) for n in names]
        Path(sets).write_text(json.dumps({"names": [dict(store="0", facts=facts, questions=questions)]}, ensure_ascii=False), encoding="utf-8")
    else:
        import numpy as np
        read, own, other = np.load(more[0]), [], []
        for q in json.loads(Path(sets).read_text(encoding="utf-8"))["names"][0]["questions"]:
            z = read[f"strict|{q['key']}"]
            for f, s in zip(q["ids"], z[:, 1] - z[:, 0]): (own if f in q["gold"] else other).append((round(float(s), 2), q["key"], f))
        print("about the one named:", sorted(s for s, *_ in own)); print("about another:", len(other), "| 3 and over:", sorted((x for x in other if x[0] >= 3), reverse=True)); print("highest:", sorted(other, reverse=True)[:12])
