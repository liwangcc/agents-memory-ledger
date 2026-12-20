"""Build a contrast set before testing single-note fallback. Never send answer keys to the HTTP service."""
from pathlib import Path
import hashlib,calendar,json
here=Path(__file__).resolve().parent

def build():
    records,queries,labels=[],[],{}
    # Two people with the same given name, distinct events, same date.
    given = ["May","June","April","Grace","Oliver","Henry","Ivy","Hugo","David","Ella","Nora","Daniel",
             "Logan","Leah","Lucas","Chloe","Theo","Oscar","Vera","Maya","Amelia","Mason","Mila","Aaron"]
    things = ["violin","camera","laptop","bicycle","guitar","printer","keyboard","suitcase","helmet","desk",
        "lamp","watch","telescope","scooter","tent","radio","shelf","jacket","piano","vase","mirror","clock","canoe","backpack"]
    colors=["red","blue","green","purple","yellow","brown","gray","white"]
    types=("exact","month","month-first","wrong-day","wrong-year","wrong-event","namesake","wrong-person")
    for i,g in enumerate(given):
        month=(5*i+4)%12+1
        month_name=calendar.month_name[month]
        year=2020+i//6
        day=1+(i*7)%25
        date=f"{year}-{month:02d}-{day:02d}"
        words=f"{day} {month_name} {year}"
        person=g+" Morgan"
        obj=things[i]
        fid=f"D1:{2*i+1}"
        records.append(dict(id=fid,content=f"{date} {person} bought a {colors[i%8]} {obj} at a local shop."))
        records.append(dict(id=f"D1:{2*i+2}",content=f"{date} {g} Taylor sold a {colors[(i+1)%8]} {obj} at a market."))
        forms=[f"What color was the {obj} that {person} bought on {words}?",
               f"What did {person} buy in {month_name} {year}?",
               f"Who bought a {obj} on {month_name} {day}, {year}?",
               f"What color was the {obj} that {person} bought on {day+2} {month_name} {year}?",
               f"What did {person} buy in {month_name} {year-1}?",
               f"Who repaired a {obj} for {person} on {words}?",
               f"What did {g} Taylor buy on {words}?",
               f"What did {g} Bailey buy on {words}?"]
        for kind,text in zip(types,forms,strict=True):
            ident=f"{kind}/{i}"
            queries.append(dict(id=ident,text=text))
            labels[ident]=[fid] if kind in types[:3] else []
    assert len(set(r["text"] for r in queries))==len(queries)==192
    return dict(facts=records,queries=queries),labels

if __name__=="__main__":
    for name,v in zip(["challenge","answers"],build(),strict=True):
        p=here/(name+".json")
        with p.open("xb") as f:f.write((json.dumps(v,indent=2)+"\n").encode())
        print(name,hashlib.sha256(p.read_bytes()).hexdigest())
