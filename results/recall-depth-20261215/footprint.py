"""Offline resident-model probe. Run in a fresh process for each GPU memory profile."""
import os,sys,math,time,statistics,gc,tempfile,platform
from pathlib import Path
from prefix import get_model,sha,load,save,torch
from val import quantize,validated,assign,attach,here
from transformers import AutoTokenizer
import numpy as np
from torch import nn
from torch.nn import functional as F

if os.name=="nt":
    root=here.parents[1]
    models=root.parent/"hermes-optimization/vendor/models"
    small=models/"qwen3-reranker-0.6b"
    assets=Path(os.environ["LOCALAPPDATA"])/"ledger-eval"
    large=tokenizer=assets/"instinct-2b-37e8252"
    service=root/"src/agents_memory_ledger/engine/semantic"
    adapters=root/"models"
    native=assets/"midpoint-validation-20261214/native.json"
else:
    models=Path("/mnt/d/aiproject/agents-memory-ledger-models")
    small=models/"qwen3-base"
    large=Path.home()/"ledger-training/remote-3080/instinct-two-20261214-a/model"
    tokenizer=here
    service=Path("/mnt/d/ledger-dates-1214-lr1/agents_memory_ledger/engine/semantic")
    adapters=Path("/mnt/d/ledger-dates-1214-lr1/models")
    native=here/"native.json"
sys.path.insert(0,str(service))
MiB=2**20
class HostLookup(nn.Module):
    """Keep the immutable table on CPU. Only the gathered rows are copied to CUDA."""
    def __init__(self,layer):
        super().__init__()
        self.table=layer.weight.detach().cpu()
        self.padding_idx=layer.padding_idx
    def forward(self,ids):
        return F.embedding(ids.cpu(),self.table,self.padding_idx).to(ids.device)

def compact(net,ids):
    assert net.model.embed_tokens.weight is net.lm_head.weight
    head=net.lm_head.weight[ids].detach().clone()
    net.model.embed_tokens=HostLookup(net.model.embed_tokens)
    net.lm_head=nn.Linear(head.size(1),len(ids),bias=False,dtype=head.dtype)
    net.lm_head.weight=nn.Parameter(head,requires_grad=False)
    return net

def stats():
    torch.cuda.synchronize()
    return {k:round(fn()/MiB,1) for k,fn in [('allocated',torch.cuda.memory_allocated),
            ('peak',torch.cuda.max_memory_allocated),('reserved',torch.cuda.memory_reserved),
            ('max_reserved',torch.cuda.max_memory_reserved)]}
def timed(f,*args):
    torch.cuda.synchronize()
    then=time.perf_counter()
    v=f(*args)
    torch.cuda.synchronize()
    return v,round((time.perf_counter()-then)*1000,2)
def summary(v):
    return [round(statistics.median(v),2),sorted(v)[math.ceil(len(v)*.95)-1]]
def main():
    bits=int(sys.argv[1])
    window=int(sys.argv[2])
    limit=int(sys.argv[3])
    assert bits in (16,8) and window>0
    gpu=torch.cuda.get_device_name()
    dest=here/f"memory-{gpu.split('RTX ')[1][:4]}-{bits}-{window}.json"
    assert not dest.exists()
    assert sha(native)=="3b18d2d5885cb4c48bdc6d21f6c9feac39dc74affff6e5ea669e073cc926d7f1"
    qs=load(native)
    torch.cuda.set_per_process_memory_fraction(limit*MiB/torch.cuda.get_device_properties(0).total_memory)
    info=dict(bits=bits,window=window,cap=limit,gpu=gpu,host=platform.system(),torch=torch.__version__,
              script=sha(Path(__file__)),epoch=2,adapter=sha(here/"2b/e2.safetensors"),native=sha(native),
              keep=sha(adapters/'keep-lora/adapter_model.safetensors'))
    tmp=tempfile.TemporaryDirectory()
    os.environ.update(SEMANTIC_DEVICE='cuda',SEMANTIC_DB=tmp.name+'/temp.db',SEMANTIC_STORE_ID='research',
                      SEMANTIC_CACHE=tmp.name,SEMANTIC_MODEL=str(models/'bge-m3'))
    import managed_server as server
    import shared_base
    assert info['keep']=='2f1e044da58070ccf9df9f712c6e639eab399863a205171e77198ead15ea7db6'
    server.load_model()
    embed=server.STATE["model"]
    assert server.STATE["ready"] and server.STATE["dim"]==1024
    def encode(texts):
        return embed.encode(texts,batch_size=16,normalize_embeddings=True,show_progress_bar=False)
    ref=encode([q['q'] for q in qs[:5]])
    tables=embed[0].auto_model.embeddings
    tables.word_embeddings=HostLookup(tables.word_embeddings)
    gc.collect()
    torch.cuda.empty_cache()
    assert np.array_equal(ref,encode([q['q'] for q in qs[:5]]))
    info['bge']=stats()
    print("BGE",info['bge'],flush=True)
    rem=get_model(small,"06").cuda()
    tok=AutoTokenizer.from_pretrained(small,local_files_only=True,padding_side='left')
    held=shared_base.Adapters(rem)
    held.attach('keep',adapters/'keep-lora')
    server.STATE.update(judge=(tok,rem,9693,2152,'cuda'),adapters=held)
    def remind(texts):return server.keep_scores(texts,"keep")
    sample=[q["q"] for q in qs[:8]]
    original=remind(sample)
    server.STATE.update(judge=(tok,compact(rem,[2152,9693]).cuda(),1,0,'cuda'))
    diff=np.abs(np.array(original)-remind(sample))
    info['reminder_diff']=dict(max=float(max(diff)),flips=int(sum((np.array(original)>.5)!=(np.array(remind(sample))>.5))))
    gc.collect()
    torch.cuda.empty_cache()
    info["plus_keep"]=stats()
    print('keep',info['plus_keep'],info['reminder_diff'],flush=True)
    net=get_model(large,"2b")
    if bits==8:assert quantize(net)==150
    compact(net,[2083,9405])
    state=attach(net.model)
    net.cuda()
    assign(state,validated("2b",2,"cuda"))
    assert sha(tokenizer/'tokenizer.json')=='5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42'
    judge_tok=AutoTokenizer.from_pretrained(tokenizer,local_files_only=True,trust_remote_code=False,padding_side='left')
    @torch.inference_mode()
    def rerank(q,docs):
        strings=[server.pair_prefix(server._JUDGE_HEAD,server._JUDGE_READINGS['strict'],q)+doc+server._JUDGE_TAIL for doc in docs]
        tokenized=judge_tok(strings,return_tensors="pt",padding=True,add_special_tokens=False)
        outs=[]
        for i in range(0,len(docs),window):
            batch={k:v[i:i+window].cuda() for k,v in tokenized.items()}
            logits=net(**batch,use_cache=False,logits_to_keep=1).logits[:,-1].float()
            outs.extend((logits[:,1]-logits[:,0]).tolist())
        return outs
    gc.collect()
    torch.cuda.empty_cache()
    info['resident']=stats()
    print("resident",info['resident'],flush=True)
    docs=[d for q in qs for d in q['docs']]
    idx=[i for i,q in enumerate(qs) if q['docs'] and (i<30 or 258<=i<268)]
    idx+=sorted(set(i for i,q in enumerate(qs) if q['docs'])-set(idx),
                key=lambda i:len(qs[i]['docs'])*(len(qs[i]['q'])+max(map(len,qs[i]['docs']))),reverse=True)[:5]
    for i in idx[:3]:rerank(qs[i]['q'],qs[i]['docs'])
    info['index_ms']=timed(encode,sorted(docs,key=len,reverse=True)[:16])[1]
    rows=[]
    for i in idx:
        q=qs[i]
        embedding,embms=timed(encode,[q['q']])
        assert np.isfinite(embedding).all()
        gaps,ms=timed(rerank,q['q'],q['docs'])
        rows.append(dict(i=i,ms=ms,embed_ms=embms,gaps=gaps))
        torch.cuda.empty_cache()
    info['queries']=stats()
    info['judge_ms']=summary([r['ms'] for r in rows])
    info['embedding_ms']=summary([r['embed_ms'] for r in rows])
    info['keep_ms']=timed(remind,sample)[1]
    print("queries",info["queries"],info['judge_ms'],flush=True)
    with torch.inference_mode():
        for w in (256,512):
            for n in (12,):
                for i in range(0,n,window):
                    ids=torch.full((min(n-i,window),w),2083,device="cuda",dtype=torch.int64)
                    y=net(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,logits_to_keep=1).logits
                    assert torch.isfinite(y).all()
            info[f"stress_{w}"]=stats()
    info['rows']=rows
    save(dest,info)
    print('success',dest,info['stress_512'],flush=True)
if __name__=='__main__':main()
