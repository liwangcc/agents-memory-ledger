"""Derive a BF16 Instinct-0.8B last-MLP control from the previous 2B experiment."""
from pathlib import Path
import json, os, hashlib

HERE = Path(__file__).resolve().parent
prior = HERE.parent / "instinct-2b-20261214"
target = HERE / "small"
def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def create():
    src = {s: (prior/s).read_text(encoding="utf8") for s in ["validate.py","features.py","trial.py","quant.py"]}
    replace_sha = "3ea8b474c562e9786835eb63e442401f5d5ebe28ad173c656c07703a88438bf2"
    orig_sha = "9d1a9edc371dd1dd1b067c1302c99122b70132cb1e7d7db029047508c8028a26"
    for name in ["features.py","trial.py","validate.py"]:
        assert orig_sha in src[name]
        src[name] = src[name].replace(orig_sha,replace_sha)
    src["features.py"] = src["features.py"].replace("if (j//16)%2==int(gpu=='3080')","").replace(
        "len(allids),2048","len(allids),1024").replace("# Interleaved whole 16-row batches keep the length distributions close.",
        "# One host, sorted 16-row batches. Training order is restored by original indices.")
    s=src["trial.py"].split("@torch.inference_mode()\ndef replay():")[0]
    s=s.replace("2B diagnostic","Instinct 0.8B diagnostic").replace("393216","221184").replace("n,2048","n,1024")
    s=s.replace("['4060','3080']","['3080']").replace("'capture.py','measure.py'","'validate.py','model/config.json','model/model.safetensors.index.json','dev.json','origin.json'")
    s=s.replace("return dict(train=reg,", """assert '3080' in torch.cuda.get_device_name()
    assert sha(work/'dev.json')=='8156eaa04e9d068cd06cbb0891d55037bbdf57f48e99d5a90b8f125bc07e49de'
    assert sha(base/'config.json')=='b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204'
    return dict(train=reg,origin=load(work/'origin.json'),""")
    s=s.replace("BF16, W8A16 and W4A16 base","BF16 base")
    src["trial.py"]=s+"""if __name__ == '__main__':
    if sys.argv[3]=='register':
        dest.mkdir()
        save(dest/'lock.json',proof())
        print('registered',sha(dest/'lock.json'))
    elif sys.argv[3]=='fit':
        assert sha(dest/'lock.json')==sys.argv[4]
        fit()
    else:raise ValueError(sys.argv[3])
"""
    src["validate.py"]=src["validate.py"].replace('"78a3b4008b4766fca201a2020d54dafbab4a0dd31dbb5367c3cbafbc5fc7db6d"',
        "sys.argv[6]").replace("bits in (4,8,16)","bits==16").replace("packet=load(data)",
        """assert sha(script)==load(pilot/"lock.json")["files"]["validate.py"]
packet=load(data)
assert packet['words']==[2083,2665,874,2233,9405,9175,9542,7179]""")
    return {p:s.encode() for p,s in src.items()}
if __name__=='__main__':
    cache=Path(os.environ["LOCALAPPDATA"])/"ledger-eval"
    small=cache/"instinct-0.8b-ca19763"
    large=cache/"instinct-2b-37e8252"
    record=json.loads((HERE.parent/"instinct-dev-20261214/wsl-instinct.json").read_bytes())["meta"]
    assert record["weights"]==sha(small/"model.safetensors-00001-of-00001.safetensors")
    tok={}
    for k in ("tokenizer_config.json","tokenizer.json"):
        tok[k]=sha(small/k)
        assert tok[k]==sha(large/k)
    cfg=json.loads((small/"config.json").read_bytes())["text_config"]
    assert [cfg[k] for k in ["num_hidden_layers","hidden_size","intermediate_size","rms_norm_eps","tie_word_embeddings"]]==[24,1024,3584,1e-6,True]
    files=create()
    target.mkdir()
    for name,raw in files.items():
        (target/name).write_bytes(raw)
    (target/"train-input.json").write_bytes((prior/"train-input.json").read_bytes())
    origin=dict(model={k:record[k] for k in ["repo","revision","weights"]},tokenizer_equal_2b=tok,
                derive=sha(Path(__file__)),source_2b={p:sha(prior/p) for p in files})
    (target/"origin.json").write_bytes((json.dumps(origin,indent=2)+"\n").encode())
    print(origin["model"])
