"""Local-only loopback service with isolated real stores, normal CPU and CUDA paths, one fresh session per query."""
from check_host import base,home,check,sha,read
import sys,os,subprocess,socket,time,json,random,re,tempfile,statistics,hashlib
from pathlib import Path
from agents_memory_ledger import config,client,sidecar
from calendar_rule import parse
from contextlib import contextmanager
begin=time.perf_counter()
def log(*msg):print(round(time.perf_counter()-begin,1),*msg,flush=True)
def save(path,obj):
    with path.open('x',encoding='utf8') as f:json.dump(obj,f,separators=(',',':'),allow_nan=False)
def spec():
    return dict(host=check(),files={k:sha(home/k) for k in ['paired.py','check_host.py','calendar_rule.py','controls.json']},
        seed=0,per_query='Independent sessions, randomized arm order. Same scored inputs required.',
        arms=['base','narrow','wide'],primary='narrow: only explicit, no initial body, first pointer, same YYYY-MM, retain threshold',
        comparator='wide: explicit, all otherwise eligible hits for one dated span with year',
        boundary='Development only. Fixed CUDA judge. Never change an automatic push or promote a release.')
@contextmanager
def service(data):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    cfg=config.load(data,{})
    opts={'service.port':'auto','recall.semantic_timeout_ms':3000,'models.embedding.mode':'local',
        'models.embedding.url':f'http://127.0.0.1:{port}','models.embedding.model':str(base/'bge-m3'),
        'models.embedding.command':[sys.executable,'-I','-B','-u','{server}'],
        'models.reranker.enabled':True,'models.reranker.model':str(base/'qwen3-base'),
        'models.reranker.adapter':str(home/'models/recall-lora/adapter.safetensors'),
        'models.reminder.adapter':str(home/'models/keep-lora')}
    (data/'memory.toml').write_text(config.changed(cfg,opts),encoding='utf8')
    cfg=config.load(data,{})
    env={k:v for k,v in os.environ.items() if not k.upper().startswith(('AGENTS_MEMORY_LEDGER_','SEMANTIC_'))}
    env['SEMANTIC_DEVICE']='cuda'
    with subprocess.Popen([sys.executable,'-B','-u',str(home/'single_service.py'),'service','run','--data-dir',str(data)],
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
        ans=call(srv,'tools/call',{'tool':'fact_store','args':dict(action='add',title=f['id'],origin='said',
                content=f['content'],keywords=[])})['result']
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
def run_one(srv,ids,query,session,arm,source):
    t=time.perf_counter()
    res=call(srv,'recall',dict(prompt=query['text'],session_id=arm+'-'+session,source=source))
    ms=(time.perf_counter()-t)*1000
    trace=res['trial']
    assert not res['degraded'] and trace['arm']==(arm if source=='explicit' else 'base'),(session,res.get('stages'))
    for k in ['extra','orig','first','ptr']:trace[k]=[ids[j] for j in trace[k]]
    trace['read']=[[ids[j],*v] for j,*v in trace['read']]
    shown=[ids[j] for j in res['fact_ids']]
    ptr=[ids[int(j)] for j in re.findall(r'(?m)^#(\d+)=',res['block'])]
    assert shown==trace['first']+trace['extra'],(session,shown,trace)
    return dict(ms=round(ms,3),shown=shown,pointers=ptr,stage=res['stages']['judge'],**trace)
def run_test(fixture,i):
    queries=fixture["queries"] if i==10 else [q for q in fixture["queries"] if parse(q["text"])]
    out=[]
    rng=random.Random(67+i)
    with tempfile.TemporaryDirectory() as folder,service(Path(folder)) as (srv,cfg):
        ids=seed(srv,cfg,fixture)
        for n,q in enumerate(queries[:3]):run_one(srv,ids,q,f'warm-{n}','base','explicit')
        for n,q in enumerate(queries):
            arms=["narrow","base"]
            rng.shuffle(arms)
            pair={a:run_one(srv,ids,q,f'check-{n}',a,'explicit') for a in arms}
            b,r=pair['base'],pair['narrow']
            assert all(b[k]==r[k] for k in ('ptr','orig','stage','read'))
            if r['first']!=b['first']:
                assert r['eligible'] and r.get('skip_extra') and not b['shown'] and r['shown']==b['ptr'][:1]
            else:
                assert b['shown']==r['shown'] and b['pointers']==r['pointers']
            check_push=i==10 and n%8==0 or n==0
            if check_push:
                for source in ['person','unverified']:
                    pp=[run_one(srv,ids,q,source+str(n),a,source) for a in arms]
                    for z in pp:del z["ms"]
                    assert pp[0]==pp[1]
            out.append(dict(qid=q['id'],pair=pair,push=check_push))
    log('done',i,len(out),sum(r["pair"]["narrow"].get("eligible",False) for r in out))
    return out

if __name__=='__main__':
    parent=home/'date-lock.json'
    assert sha(parent)=='fea4a58185986372aca73bb822c047661dfa71241f2c0b1b823bb600059ca929'
    assert spec()==read(parent)
    reg=dict(parent=sha(parent),labels=sys.argv[2],files={k:sha(home/k) for k in
        ['challenge.json','confirm.py','single_service.py']},seed=67,
        design='Original and narrow single-note. 192 new templated cases and 240 repeated date queries. Report all changes including negative cases.')
    lock=home/'confirm-lock.json'
    if sys.argv[1]=='register':
        save(lock,reg)
        print('registered',sha(lock))
    else:
        assert sys.argv[1]=='run' and reg==read(lock) and sha(lock)==sys.argv[3]
        dest=home/'confirmed'
        dest.mkdir(exist_ok=True)
        src=read(home/"samples.json")+[read(home/"challenge.json")]
        for i in [10,*range(10)]:
            f=dest/f"{i}.json"
            if not f.exists():
                save(f,dict(index=i,lock=sha(lock),rows=run_test(src[i],i)))
            assert read(f)['lock']==sha(lock)
            log('sealed',i,sha(f))
