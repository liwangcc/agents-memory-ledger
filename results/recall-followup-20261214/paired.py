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
    with subprocess.Popen([sys.executable,'-B','-u',str(home/'calendar_rule.py'),'service','run','--data-dir',str(data)],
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
def run(fixture,idx,smoke=False):
    rng=random.Random(idx+1)
    controls=idx==10
    with tempfile.TemporaryDirectory() as folder,service(Path(folder)) as (srv,cfg):
        ids=seed(srv,cfg,fixture)
        queries=fixture['queries']
        log('ready',idx,len(ids),len(queries))
        for i,q in enumerate(queries[:3]):run_one(srv,ids,q,'warm-'+str(i),'base','explicit')
        output=[]
        for i,q in enumerate(queries):
            eligible=bool(parse(q['text']))
            arms=['base','wide','narrow'] if eligible or controls or smoke else ['base']
            rng.shuffle(arms)
            results={arm:run_one(srv,ids,q,'q'+str(i),arm,'explicit') for arm in arms}
            base_r=results['base']
            for r in results.values():
                assert all(r[k]==base_r[k] for k in ('orig','ptr','read','stage')),(i,'first hop drift')
                if r['first']==base_r['first']:
                    assert r['shown']==base_r['shown'] and r['pointers']==base_r['pointers'],(i,'second hop drift')
            push={}
            if controls or smoke or eligible and not any(row['push'] for row in output):
                for source in ['person','unverified']:
                    key=source+'-'+str(i)
                    calls=[run_one(srv,ids,q,key,arm,source) for arm in ('base','wide','narrow')]
                    assert all({k:v for k,v in z.items() if k!='ms'}=={k:v for k,v in calls[0].items() if k!='ms'} for z in calls)
                    push[source]=dict(consistent=True,stage=calls[0]['stage'])
            output.append(dict(qid=q['id'],eligible=eligible,arms=results,push=push))
            if (i+1)%50==0:log(idx,i+1)
        log('done',idx,len(output),sum(r['eligible'] for r in output),
            [sum(r['arms']['base']['shown']!=r['arms'][a]['shown'] for r in output if a in r['arms']) for a in ['narrow','wide']])
        return output
def main():
    op=sys.argv[1]
    samples=read(home/'samples.json')+[read(home/'controls.json')]
    if op=='smoke':
        run(dict(facts=samples[10]['facts'],queries=samples[10]['queries'][:3]),10,True)
        return
    lock=home/'date-lock.json'
    if op=='register':
        save(lock,spec())
        print('registered',sha(lock))
        return
    assert op=='run' and sha(lock)==sys.argv[2] and spec()==read(lock)
    dest=home/'paired'
    dest.mkdir(exist_ok=True)
    for i in [10,*range(10)]:
        path=dest/f'{i}.json'
        if path.exists():
            assert read(path)['lock']==sha(lock) and len(read(path)['rows'])==len(samples[i]['queries'])
            continue
        rows=run(samples[i],i)
        save(path,dict(lock=sha(lock),index=i,rows=rows))
        log('sealed',i,sha(path))
if __name__=='__main__':main()
