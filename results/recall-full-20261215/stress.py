"""Separate cold starts for a bounded allocator and an intentionally wrong recall adapter."""
from service import *
from concurrent.futures import ThreadPoolExecutor

def run(bad):
    with tempfile.TemporaryDirectory() as d:
        d=Path(d)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0))
            port=sock.getsockname()[1]
        cfg=config.load(d,{})
        limit=3210
        script=f'import torch,runpy,sys; torch.cuda.set_per_process_memory_fraction({limit}*2**20/torch.cuda.get_device_properties(0).total_memory);runpy.run_path(sys.argv[1],run_name="__main__")'
        opts={'models.embedding.mode':'local','models.embedding.url':f'http://127.0.0.1:{port}',
              'models.embedding.model':str(base/'bge-m3'),'models.embedding.command':[sys.executable,'-I','-B','-u','-c',script,'{server}'],
              'models.reranker.enabled':True,'models.reranker.profile':profile,'models.reranker.model':str(large),
              'models.reranker.adapter':str(home/'models/recall-lora/adapter.safetensors' if bad else adapter),
              'models.reminder.adapter':str(home/'models/keep-lora'),'models.reminder.model':str(small)}
        (d/config.FILE).write_text(config.changed(cfg,opts),encoding='utf8')
        cfg=config.load(d,{})
        db=cfg.file(cfg.values['storage']['database'])
        import sqlite3
        cn=sqlite3.connect(db)
        cn.execute('create table facts (fact_id integer primary key,content text,tags text,trust_score real)')
        cn.executemany('insert into facts values(?,?,?,?)',[(i,'A样例'+str(i)+'问题记忆'*123,'',1.) for i in range(1,13)])
        cn.commit()
        cn.close()
        url=sidecar.address(cfg)
        store=sidecar.store_id(db)
        os.environ.update(OMP_NUM_THREADS='4',SEMANTIC_DEVICE='cuda')
        start=time.monotonic()
        p=sidecar.start(cfg)
        try:
            while (h:=sidecar.state(cfg,p))['state'] not in ('ready','indexing'):
                assert h['state']=='starting' and time.monotonic()-start<150,h
                time.sleep(.3)
            assert h['judge_loaded']==h['reminder_loaded']==(not bad),h
            print(h,flush=True)
            def request(route,**kwargs):
                code,r=sidecar.send(url,store,'/'+route,kwargs,timeout=45.)
                assert code==200,(code,route)
                return r
            rows=request('embed',texts=['记忆'*1400]*3)['vectors']
            assert all(len(v)==1024 and abs(sum(x*x for x in v)-1)<.005 for v in rows)
            if bad:
                assert sidecar.send(url,store,'/judge',dict(query='abc'),timeout=2)[0]==404
                return dict(embedding=True,wrong_rejected=True)
            assert request('sync')['facts_indexed']==12
            def recall():
                r=request('judge',query='测试'*250,ids=list(range(1,13)),k=0,scores_only=True)
                assert len(r['facts'])==12 and all(math.isfinite(f['strict']) for f in r['facts'])
                return r
            def remind():
                r=request('keep',sentences=['I moved my desk this morning. '*35]*16)
                assert len(r['scores'])==16 and all(0<=v<=1 for v in r['scores'])
                return r
            ref=recall()
            keep=remind()
            with ThreadPoolExecutor(2) as pool:
                job=pool.submit(recall)
                second=pool.submit(remind)
                assert job.result()['facts']==ref['facts']
                assert second.result()['scores']==keep['scores']
            return dict(limit=limit,concurrent=True,judge_ms=ref['ms'],keep_ms=keep['ms'])
        finally:
            sidecar.stop(p)
            print((d/sidecar.OUTPUT).read_text(encoding='utf8')[-850:])
if __name__=='__main__':
    out=dict(bad=run(True),good=run(False))
    print(out)
    write(here/(tag+'.json'),out)
