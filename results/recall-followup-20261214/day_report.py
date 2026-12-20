"""Check counterfactual dates and estimate stricter admission from the verified single-note receipts."""
from date_report import *
import re
from calendar_rule import DATE

def main(dataset,out=here):
    counter=read(here/"boundary.json")
    assert counter["script"]==sha(here/"boundary.py")=="eb50a4491f57773b6584ea0a4f259adbeb6edc687fe06f9b4871a353138ba28b"
    effects=defaultdict(Counter)
    assert len(counter["rows"])==len(set(r["qid"] for r in counter["rows"]))==15
    for row in counter["rows"]:
        kind=row["qid"].split("/")[1]
        b,r=[row["pair"][arm] for arm in ("base","narrow")]
        assert b["read"]==r["read"]
        if r["shown"]!=b["shown"]:
            assert not b["shown"] and r["skip_extra"] and r["shown"]==b["ptr"][:1]
        effects[kind].update(n=1,original_nonempty=int(bool(b["shown"])),changed=int(b["shown"]!=r["shown"]))
    data=source(dataset)
    fixtures=[prepare(sample) for sample in data]
    with (here/"single-rows.csv").open(encoding="utf-8-sig",newline="") as f:events=list(csv.DictReader(f))
    groups=defaultdict(Counter)
    codes=[]
    for row in events:
        i=int(row["index"])
        fixture=fixtures[i]
        q=fixture["queries"][int(row["qid"])]
        date=DATE.search(q["text"])
        day=date["d1"] or date["d2"]
        body=next(v["content"] for v in fixture["facts"] if v["id"]==row["candidate"])
        match=not day or int(re.match(r"\d+",day)[0])==int(body[8:10])
        stat=Counter(changes=1)
        if q["category"]==5:
            stat.update(adv_new=1,refusal_delta=int(row["after_refused"])-int(row["before_refused"]))
        else:
            stat.update(valid=1,hits=int(row["label"]),delta_f1_points=100*(float(row["after_f1"])-float(row["before_f1"]))/1540)
        for g,on in [("any_day",True),("match_day_if_given",match),("month_only",not day),
                      ("same_day",day and match),("different_day",not match)]:
            if on:groups[g].update(stat)
        codes.append(dict(index=i,qid=q["id"],day=day,stamp=body[:10],kept=match))
    result=dict(controls=effects,replay=groups,cases=codes)
    (out/"day-report.json").write_bytes((json.dumps(result,indent=2)+"\n").encode())
    return result
if __name__=="__main__":
    print(main(sys.argv[1])["replay"])
