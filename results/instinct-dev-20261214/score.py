"""GPU-only development comparison. No service, no network or acceptance sets."""
import argparse
import gc
import hashlib
import json
import os
import platform
import time
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1",HF_HUB_DISABLE_PROGRESS_BARS="1",TOKENIZERS_PARALLELISM="false")
import inputs as inp
import judge
from judge import train as t
import torch
import numpy as np
from v4_data import check_base, file_sha, BASE_SHA, LEGACY_SHA

expected = "3ea8b474c562e9786835eb63e442401f5d5ebe28ad173c656c07703a88438bf2"
prior = inp.load(inp.out.parent/"recall-audit-20261214/template.json")
assert prior["revision"] == "ca19763f16090ee680b66c0964e18c1bbed3659a"
assert t.prompt_hashes("v4")==inp.prev["prompt_sha256"]
assert inp.text_sha=="c7679863b74bc38df30d5081f19336a1f1609bfb68c60c55a6bc3aa60950d0ec"


def check_model(path,model):
    if model == "instinct":
        names = prior["files"] | {"model.safetensors-00001-of-00001.safetensors":expected}
        for name,digest in names.items():
            assert file_sha(path/name)==digest, name
        return dict(repo=prior["repo"],revision=prior["revision"],weights=expected)
    check_base(path)
    return dict(weights=BASE_SHA,adapter=LEGACY_SHA if model=="live" else None)


@torch.inference_mode()
def score(arm, folder, tag, quick=False):
    t.set_seed(0)
    isinst = arm=="instinct"
    path=folder if isinst else inp.base
    print(arm,"verifying",flush=True)
    meta=check_model(path,arm)
    ans=t.lora.Answers(path,"v4")
    tok=ans.tokenizer
    if isinst:
        assert ans.ids == [2083,9405]
        for word,ref in prior["token_ids"].items():
            assert tok.encode(word,add_special_tokens=False)==ref
        groups=[[prior["token_ids"][v][0] for v in (w,w.capitalize()," "+w," "+w.capitalize())] for w in ("no","yes")]
        ex=inp.rows[0][3]
        system=inp.head.split("system\n",1)[1].split("<|im_end|>")[0]
        sample=tok.apply_chat_template([dict(role="system",content=system),
            dict(role="user",content=ex[len(inp.head):-len(inp.tail)])],tokenize=False,
            add_generation_prompt=True,enable_thinking=False)
        assert sample==ex
    else:
        groups=[[i] for i in ans.ids]
    prompts=[r[3] for r in inp.rows]
    texts=prompts+[text for _,_,seq in inp.bundles for text in seq]
    ids=tok(texts,add_special_tokens=False,verbose=False)["input_ids"]
    assert max(map(len,ids)) <= 512
    if not isinst:
        assert inp.verify_internal(tok)==ids[:len(prompts)]
    assert len(ids)==5739
    print(arm,"loading weights",flush=True)
    with torch.inference_mode(False):
        net=t.lora.load_base(path)
        if arm=="live":
            net=judge.legacy_adapter(net,inp.live)
    net.eval()
    meta.update(gpu=torch.cuda.get_device_name(),platform=platform.system(),versions=t.versions(),
                text_sha256=inp.text_sha,strict_sha256=t.prompt_hashes("v4")["strict"],
                script_sha256=file_sha(Path(__file__)),input_script_sha256=file_sha(inp.out/"inputs.py"),
                ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),token_groups=groups,
                n=len(ids),max_tokens=max(map(len,ids)),model=net.__class__.__name__,quick=quick)
    print(arm,meta,flush=True)
    flat=groups[0]+groups[1]
    def forward(batch):
        logits=t.lora.last_logits(net,ans,batch)
        return logits[:,flat].cpu().numpy()
    def call(seq):
        batch=tok(seq,padding=True,add_special_tokens=False,return_tensors="pt").to(net.device)
        logits=net(**batch,use_cache=False,logits_to_keep=1).logits[:,-1].float()
        return logits[:,flat].cpu().numpy()
    nonempty=[r for r in inp.bundles if r[1]]
    for _,_,seq in nonempty[:6]:
        call(seq)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    raw=dict(internal={},jdev={},sdev={})
    lat=dict(jdev={},sdev={})
    if not quick:
        for i in range(0,len(prompts),16):
            data=forward(ids[i:min(i+16,len(prompts))])
            for r,values in zip(inp.rows[i:i+16],data,strict=True):
                raw["internal"][r[0]]=values.tolist()
            if i%800==0:
                print(arm,"internal",i,flush=True)
    for idx,(k,keys,seq) in enumerate(inp.bundles):
        section="jdev" if idx<len(inp.j) else "sdev"
        if quick and not (idx<65 or len(inp.j)<=idx<len(inp.j)+25):
            continue
        if seq:
            start=time.perf_counter()
            values=call(seq)
            lat[section][k]=(time.perf_counter()-start)*1000
            raw[section][k]={kk:val.tolist() for kk,val in zip(keys,values,strict=True)}
        else:
            raw[section][k]={}
        if idx%80==0:
            print(arm,"query",idx,flush=True)
    meta.update(peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
    for label,times in lat.items():
        vals=list(times.values())
        print(arm,label,len(vals),np.percentile(vals,[50,95]),meta["peak_MiB"],flush=True)
    if not quick and isinst:
        # Directly check a sample with and without left padding.
        chosen=[(k,keys,seq) for k,keys,seq in nonempty if len(seq)>1][::7]
        checks=[]
        for k,keys,seq in chosen:
            ix=min(range(len(seq)),key=lambda i:len(tok.encode(seq[i],add_special_tokens=False)))
            values=(raw["jdev"] if k in raw["jdev"] else raw["sdev"])[k][keys[ix]]
            single=call([seq[ix]])[0].tolist()
            checks.append([k,keys[ix],values,single])
        meta["padding_checks"]=checks
    target=inp.out/f"{tag}-{arm}.json"
    with target.open("x",encoding="utf8") as f:
        json.dump(dict(meta=meta,logits=raw,ms=lat),f,allow_nan=False,separators=(",",":"))
    print("saved",target,file_sha(target),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("tag")
    parser.add_argument("arms",choices=["live","base","instinct"],nargs="+")
    parser.add_argument("--quick",action="store_true")
    args=parser.parse_args()
    for arm in args.arms:
        score(arm,args.folder,args.tag,args.quick)
        gc.collect()
        torch.cuda.empty_cache()
