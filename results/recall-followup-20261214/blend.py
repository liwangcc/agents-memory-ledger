"""One exploratory midpoint in parameter space. No fitted coefficient or production update."""
from half import here,root,local_recipe,plan,control,train,flow,run,load,file_sha,save
from safetensors.torch import load_file,save_file
import json,torch,sys,time

out=here/"midpoint"
base=root/"models/recall-lora/adapter.safetensors"
half=run/"epoch-2"
def build():
    import judge
    assert file_sha(base)==judge.LEGACY_SHA
    check=load(run/"selection/selection.json")["results"][1]
    assert file_sha(half/"adapter_model.safetensors")==check["adapter_sha256"]
    live=load_file(str(base))
    new=load_file(str(half/"adapter_model.safetensors"))
    cfg=load(half/"adapter_config.json")
    assert cfg["lora_alpha"]==cfg["r"]==16 and not cfg["use_rslora"]
    state={}
    # The legacy adapter has scale 32/16. The epoch-2 PEFT adapter has scale 16/16.
    # [B_live, B_half/2] @ [A_live; A_half] is exactly their mean weight update.
    for j in range(56):
        p=f"base_model.model.model.layers.{j//2}.self_attn.{('q_proj','v_proj')[j%2]}.lora_"
        a,b=p+"A.weight",p+"B.weight"
        a1,b1=live.pop(str(j)+".a"),live.pop(str(j)+".b")
        a2,b2=new.pop(a),new.pop(b)
        assert a1.shape==a2.shape and b1.shape==b2.shape and a1.shape[0]==b1.shape[1]==16
        assert a1.dtype==b1.dtype==a2.dtype==b2.dtype==torch.float32
        state[a]=torch.cat([a1,a2],0)
        state[b]=torch.cat([b1,b2*.5],1)
        # Check in float64 against independently applied source projections.
        x=torch.linspace(-1,1,a1.shape[1],dtype=torch.float64)
        y=b1.double()@(a1.double()@x)+.5*(b2.double()@(a2.double()@x))
        assert torch.allclose(state[b].double()@(state[a].double()@x),y,atol=1e-10,rtol=1e-10)
    assert not live and not new
    cfg.update(r=32,lora_alpha=32)
    out.mkdir()
    save(out/"adapter_config.json",cfg)
    save_file(state,str(out/"adapter_model.safetensors"),metadata={"format":"pt"})
    save(out/"inputs.json",dict(live=file_sha(base),half=check["adapter_sha256"],script=file_sha(here/"blend.py"),
        scale=[.5,.5],policy="exploratory only, unchanged J and S actions, no promotion",
        files={k:file_sha(out/k) for k in ("adapter_model.safetensors","adapter_config.json")}))
    print("registered",file_sha(out/"inputs.json"),flush=True)
def main():
    with local_recipe():
        lock,_=plan()
        control.verify_run(run,lock)
        train.set_seed(0)
        build()
        ans,data,*_=flow.fit.checked(flow.s.BASE,lock)
        dev=[x for x in data if x.dev and not x.key.startswith("scenario-v1/")]
        j,s=flow.questions(lock["inputs"]["registration"])
        assert len(dev)==2932 and len(j)==258 and len(s)==88
        internal,scores=flow.s.score_dev(flow.s.BASE,out,ans,dev,j+s)
        js={r["key"]:scores.pop(r["key"]) for r in j}
        jm,jr=flow.s.j_metrics(j,js)
        sm,sr=flow.metrics.s_metrics(s,scores)
        save(out/"scores.json",dict(lock=file_sha(out/"inputs.json"),internal=internal,jdev=js,sdev=scores,receipts=jr,s_receipts=sr))
        print("midpoint",flow.s.loss_old(dev,internal),jm,sm,file_sha(out/"scores.json"))
if __name__=="__main__":
    main()
