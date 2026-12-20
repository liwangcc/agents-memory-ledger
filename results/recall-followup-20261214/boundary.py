"""Counterfactuals for the three previously observed control triggers. No further training."""
from confirm import run_test,sha,save,home,read,spec
import sys
def fixture():
    data=read(home/"controls.json")
    original={r["id"]:r["text"] for r in data["queries"]}
    tests=[]
    for k,name,date,wrong,month,year in [
        ("day","Ava","May 2nd, 2023","May 3rd, 2023","June 2nd, 2023","May 2nd, 2021"),
        ("other-year","Alice","May 2, 2022","May 3, 2022","June 2, 2022","May 2, 2021"),
        ("leap","Bob","February 29, 2024","February 28, 2024","March 29, 2024","February 29, 2020")]:
        q=original[k]
        assert name in q and date in q
        for kind,text in [("original",q),("day",q.replace(date,wrong)),("month",q.replace(date,month)),
                          ("year",q.replace(date,year)),("person",q.replace(name,"Clara"))]:
            tests.append(dict(id=k+"/"+kind,text=text))
    return dict(facts=data["facts"],queries=tests)
if __name__=="__main__":
    assert sha(home/"confirm-lock.json")=="518e81d8672e118a7ce9c11fa350c341e3eb6f7195e14ec105afa20e4696538a"
    assert spec()==read(home/"date-lock.json")
    assert all(sha(home/k)==v for k,v in read(home/"confirm-lock.json")["files"].items())
    assert sha(home/"boundary.py")==sys.argv[1]
    rows=run_test(fixture(),10)
    save(home/"boundary.json",dict(script=sys.argv[1],rows=rows))
    for r in rows:print(r["qid"],r["pair"]["base"]["shown"],r["pair"]["narrow"]["shown"])
