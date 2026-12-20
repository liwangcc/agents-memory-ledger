from pathlib import Path
import os,sys,time,re,socket,tempfile,subprocess
from contextlib import contextmanager
from score import here,live,mid,read,write,sha,proof
sys.path.insert(0,'/mnt/d/ledger-dates-1214-lr1')
from check_host import base,home,check
from agents_memory_ledger import config,client,sidecar
@contextmanager
def service(data,adapter):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    cfg=config.load(data,{})
    opts={'service.port':'auto','recall.semantic_timeout_ms':3000,'models.embedding.mode':'local',
        'models.embedding.url':f'http://127.0.0.1:{port}','models.embedding.model':str(base/'bge-m3'),
        'models.embedding.command':[sys.executable,'-I','-B','-u','{server}'],
        'models.reranker.enabled':True,'models.reranker.model':str(base/'qwen3-base'),
        'models.reranker.adapter':str(adapter),
        'models.reminder.adapter':str(home/'models/keep-lora')}
    (data/'memory.toml').write_text(config.changed(cfg,opts),encoding='utf8')
    cfg=config.load(data,{})
    env={k:v for k,v in os.environ.items() if not k.upper().startswith(('AGENTS_MEMORY_LEDGER_','SEMANTIC_'))}
    env['SEMANTIC_DEVICE']='cuda'
    with subprocess.Popen([sys.executable,'-B','-u','-m','agents_memory_ledger','service','run','--data-dir',str(data)],
            env=env,cwd=str(home),stdout=subprocess.DEVNULL) as p:
        try:
            start=time.monotonic()
            while not (srv:=client.find(data)):
                assert time.monotonic()-start<45 and p.poll() is None,'service start'
                time.sleep(.1)
            def health():return client.call(srv,'GET','/v1/health',instance='benchmark')[1]['semantic']
            while (h:=health())['state'] not in ('ready','indexing'):
                assert h['state']!='failed' and time.monotonic()-start<210,(h['state'],h.get('reason'))
                time.sleep(.4)
            assert h['device']=='cuda' and h['judge_loaded'] and h['reminder_loaded'],h
            yield srv,cfg
        except BaseException:
            if (data/sidecar.OUTPUT).is_file():
                print((data/sidecar.OUTPUT).read_text(errors='replace')[-1000:],flush=True)
            raise
        finally:
            try:client.stop(data,wait=5)
            finally:
                if p.poll() is None:p.terminate()
def call(srv,url,payload):
    status,res=client.call(srv,'POST','/v1/'+url,payload,instance='benchmark',timeout=40.)
    assert status==200,(status,url,str(res)[:190])
    return res
def seed(srv,cfg,fixture):
    ids={}
    for f in fixture['facts']:
        ans=call(srv,'tools/call',{'tool':'fact_store','args':dict(action='add',title=f.get('title',f['id']),origin='said',
                content=f['content'],keywords=f.get('keywords',[]))})['result']
        assert ans['status']=='added',(f['id'],ans['status'])
        ids[ans['fact_id']]=f['id']
    assert len(ids)==len(fixture['facts'])
    url=sidecar.address(cfg)
    store=sidecar.store_id(cfg.file(cfg.values['storage']['database']))
    stop=time.monotonic()+210
    while sidecar.lacking(url,store,index=True,timeout=30.)!=0:
        assert time.monotonic()<stop,'index timeout'
        time.sleep(.3)
    return ids

def search(srv,ids,q,source,sid):
    start=time.perf_counter()
    r=call(srv,'recall',dict(prompt=q["text"],session_id=sid,source=source))
    ms=(time.perf_counter()-start)*1e3
    assert not r["degraded"],r["stages"]
    return dict(qid=q["id"],ms=round(ms,3),shown=[ids[k] for k in r["fact_ids"]],
                ptr=[ids[int(i)] for i in re.findall(r'(?m)^#(\d+)=',r["block"])],stage=r["stages"]["judge"])
def main():
    lock=here/"service-lock.json"
    assert sha(lock)==sys.argv[1]
    reg=read(lock)
    assert reg["parent"]==sha(here/"lock.json") and proof()==read(here/"lock.json")["files"]
    assert all(sha(here/k)==v for k,v in reg["files"].items())
    assert check()["package"]==reg["packet"]
    for i,fixture in enumerate(read(here/"fixtures.json")):
        for arm in (["live","mid"] if not i else ["mid","live"]):
            dest=here/("http-"+fixture["id"]+"-"+arm+".json")
            if dest.exists():
                assert read(dest)["lock"]==sha(lock)
                continue
            with tempfile.TemporaryDirectory() as d,service(Path(d),live if arm=="live" else mid) as (srv,cfg):
                ids=seed(srv,cfg,fixture)
                for j,q in enumerate(fixture["queries"][:3]):search(srv,ids,q,"explicit","warm-"+str(j))
                result={}
                for source in ["explicit","person"]:
                    result[source]=[search(srv,ids,q,source,source+"-"+str(j)) for j,q in enumerate(fixture["queries"])]
                write(dest,dict(arm=arm,fixture=fixture["id"],lock=sha(lock),data=result))
                print(dest.name,sha(dest),flush=True)
if __name__=="__main__":main()
