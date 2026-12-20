"""Reuse the isolated paired service launcher, with unmodified package entry point."""
from prepare import here,repo,previous,sha,read,save
def make():
    prior=(previous/"paired.py").read_text(encoding="utf8")
    assert sha(previous/"paired.py")==read(previous/"date-lock.json")["files"]["paired.py"]
    body=prior[prior.index("@contextmanager"):prior.index("def run_one(")]
    body=body.replace("def service(data):","def service(data,adapter):")
    body=body.replace("str(home/'models/recall-lora/adapter.safetensors')","str(adapter)")
    body=body.replace("str(home/'calendar_rule.py')","'-m','agents_memory_ledger'")
    body=body.replace("title=f['id']","title=f.get('title',f['id'])").replace("keywords=[]","keywords=f.get('keywords',[])")
    return body
def build():
    fixtures=[]
    for code in ["semantic","two-hop"]:
        v=read(repo/f"benchmarks/synthetic-{code}.json")
        fixtures.append(dict(id=code,facts=v["facts"],queries=[dict(id=q["id"],text=q["text"]) for q in v["queries"]]))
    return fixtures
if __name__=="__main__":
    raw=(here/"http_template.txt").read_text(encoding="utf8").replace("# HTTP_HELPERS",make())
    (here/"http_check.py").write_bytes(raw.encode())
    assert read(here/"fixtures.json")==build()
    save(here/"service-lock.json",dict(parent=sha(here/"lock.json"),packet=sha(previous/"package.json"),
         files={p:sha(here/p) for p in ("http_check.py","fixtures.json")},
         source={k:sha(repo/f"benchmarks/synthetic-{k}.json") for k in ("semantic","two-hop")},
         rule="Same stores. Real HTTP, both explicit and person, independent fresh sessions, original package. Report all regressions and token pointers."))
    print(sha(here/"service-lock.json"))
