from pathlib import Path
import os,sys,time,re,socket,tempfile,subprocess,json,math,hashlib
from contextlib import contextmanager
here=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2,allow_nan=False)
if os.name=='nt':
    home=here.parents[1]
    base=home.parent/'hermes-optimization/vendor/models'
    small=base/'qwen3-reranker-0.6b'
    large=Path(os.environ['LOCALAPPDATA'])/'ledger-eval/instinct-2b-37e8252'
    prior=here.parent/'recall-depth-20261215'
    fixtures=here.parent/'midpoint-validation-20261214/fixtures.json'
    src=home/'src'
else:
    home=here
    base=Path('/mnt/d/aiproject/agents-memory-ledger-models')
    small=base/'qwen3-base'
    large=Path.home()/'ledger-training/remote-3080/instinct-1215'
    prior=here.parent/'ledger-depth-1215'
    fixtures=here/'fixtures.json'
    src=home/'src'
sys.path.insert(0,str(src))
profile,depth,tag=sys.argv[1:4]
adapter=(prior if depth=='4' else here)/'2b/e2.safetensors'
if profile=='standard': adapter=home/'models/recall-lora/adapter.safetensors'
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
        'models.reranker.enabled':True,'models.reranker.model':str(small if profile=='standard' else large),
        'models.reranker.profile':profile,'models.reminder.model':str(small),'lifecycle.idle_seconds':600,
        'models.reranker.adapter':str(adapter),
        'models.reminder.adapter':str(home/'models/keep-lora')}
    if os.name!='nt':
        deps=Path.home()/'ledger-training/remote-3080/instinct-two-20261214-a/deps'
        opts['models.embedding.command']=[sys.executable,'-I','-B','-u',str(here/'meter.py'),str(deps),'{server}']
    (data/'memory.toml').write_text(config.changed(cfg,opts),encoding='utf8')
    cfg=config.load(data,{})
    env={k:v for k,v in os.environ.items() if not k.upper().startswith(('AGENTS_MEMORY_LEDGER_','SEMANTIC_'))}
    env['SEMANTIC_DEVICE']='cuda'
    env['PYTHONPATH']=str(src)
    env['OMP_NUM_THREADS']='4'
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
            assert h.get("judge_profile")==profile,h
            print('ready',profile,round(time.monotonic()-start,1),flush=True)
            yield srv,cfg,round(time.monotonic()-start,2),p.pid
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
    if r['degraded']:print('degraded',q['id'],r['stages'],flush=True)
    return dict(qid=q["id"],ms=round(ms,3),degraded=r['degraded'],shown=[ids[k] for k in r["fact_ids"]],
                ptr=[ids[int(i)] for i in re.findall(r'(?m)^#(\d+)=',r["block"])],stage=r["stages"]["judge"])

def main():
    out=here/tag
    out.mkdir(exist_ok=False)
    for fixture in read(fixtures):
        with tempfile.TemporaryDirectory() as d,service(Path(d),adapter) as (srv,cfg,load_s,pid):
            ids=seed(srv,cfg,fixture)
            url=sidecar.address(cfg)
            store=sidecar.store_id(cfg.file(cfg.values['storage']['database']))
            def send(route, **kwargs):
                status,r=sidecar.send(url,store,'/'+route,kwargs,timeout=30.)
                assert status==200,(route,status,r)
                return r
            bodies=[q['text'] for q in fixture['queries'][:8]]
            emb=send('embed',texts=bodies)['vectors']
            assert all(len(v)==1024 and abs(sum(x*x for x in v)-1)<.005 for v in emb)
            keep=send('keep',sentences=bodies)['scores']
            assert len(keep)==len(bodies) and all(0<=x<=1 for x in keep)
            wanted=list(ids)[:10][::-1]
            args=dict(query=bodies[0],ids=wanted,k=0,scores_only=True)
            short=send('judge',**args)['facts']
            assert [r['fact_id'] for r in short]==wanted
            assert send('keep',sentences=bodies)['scores']==keep
            assert send('judge',**args)['facts']==short
            for j,q in enumerate(fixture["queries"][:3]):search(srv,ids,q,"explicit","warm-"+str(j))
            result={}
            for source in ["explicit","person"]:
                result[source]=[search(srv,ids,q,source,source+"-"+str(j)) for j,q in enumerate(fixture["queries"])]
                print(fixture['id'],source,len(result[source]),flush=True)
            stress=send('judge',query='问'*500,ids=wanted,k=0,scores_only=True)
            assert len(stress['facts'])==len(wanted) and all(math.isfinite(f['strict']) for f in stress['facts'])
            peak=read(Path(d)/'allocator.json') if os.name!='nt' else None
            write(out/(fixture['id']+'.json'),dict(profile=profile,depth=depth,adapter=sha(adapter),peak=peak,
                fixture=sha(fixtures),load_s=load_s,keep=keep,short=short,stress_ms=stress['ms'],
                embed=hashlib.sha256(json.dumps(emb).encode()).hexdigest(),data=result))
if __name__=='__main__':main()
