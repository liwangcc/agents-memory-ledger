"""Create label-free independent candidates and equivalent native judge inputs."""
import hashlib,json,math,re,sys,os
from pathlib import Path
from collections import Counter,defaultdict
here=Path(__file__).resolve().parent
repo=here.parents[1]
previous=here.parent/"recall-followup-20261214"
local=Path(os.environ.get("LOCALAPPDATA","."))/"ledger-eval"/here.name
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):
    with p.open("xb") as f:f.write((json.dumps(v,ensure_ascii=False,separators=(',',':'),allow_nan=False)+"\n").encode())
def read(p):return json.loads(p.read_bytes())
def cases(path):
    assert sha(path)=="d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
    data=[d for d in read(path) if not d["question_id"].endswith("_abs") and d["question_type"]!="knowledge-update"]
    assert len({x["question_id"] for x in data})==len(data)==398
    return data
def tokens(text):
    return re.findall(r"\w+",text.lower())
def search(query,history,dates):
    # Use every user and assistant turn. Do not read answer fields. Select unique turns by best scoring chunk.
    words=set(tokens(query))
    chunks=[]
    freq=Counter()
    for i,(s,date) in enumerate(zip(history,dates,strict=True)):
        for j,t in enumerate(s):
            text=" ".join(t["content"].split())
            for pos in range(0,len(text),455):
                content=f"{date} {t['role']}: {text[pos:pos+455]}"
                tt=tokens(content)
                counts=Counter(w for w in tt if w in words)
                chunks.append((f"{i}/{j}",pos,content,len(tt),counts))
                freq.update(counts.keys())
    n=len(chunks)
    avg=sum(c[3] for c in chunks)/n
    idf={w:math.log(1+(n-v+.5)/(v+.5)) for w,v in freq.items()}
    def score(c):
        k=1.2*(.25+.75*c[3]/avg)
        return sum(idf[w]*v*2.2/(v+k) for w,v in c[4].items())
    best={}
    for c in sorted(chunks,key=score,reverse=True):
        best.setdefault(c[0],c[1:3])
        if len(best)==20:break
    assert len(best)>=5
    return dict(refs=list(best),offsets=[v[0] for v in best.values()],docs=[v[1] for v in best.values()])
def main():
    sys.path.insert(0,str(here.parent/"instinct-dev-20261214"))
    import inputs as x
    local.mkdir(parents=True,exist_ok=True)
    data=cases(Path(sys.argv[1]))
    js=[dict(id=k,q=qs["q"],docs=[d["doc"] for d in qs["docs"]],refs=docs) for (k,docs,_),qs in zip(x.bundles,x.j+x.s,strict=True)]
    assert len(js)==346 and sum(len(q["docs"]) for q in js)==2807
    save(local/"native.json",js)
    independent=[]
    for idx,q in enumerate(data):
        bundle=search(q["question"],q["haystack_sessions"],q["haystack_dates"])
        independent.append(dict(id=q["question_id"],q=q["question"],**bundle))
        if idx%100==0:print(idx,flush=True)
    save(local/"unseen.json",independent)
    assert not set(q['q'] for q in js)&set(q['q'] for q in independent)
    public=[{k:v for k,v in row.items() if k not in ("docs","q")} for row in independent]
    save(here/"candidates.json",public)
    print("locked inputs",len(independent),sum(len(q['docs']) for q in independent),flush=True)
if __name__=="__main__":main()
