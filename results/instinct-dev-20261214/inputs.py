"""Load only dev partitions. Reconstruct the exact prompts used in the B2 comparison."""
from pathlib import Path
import hashlib
import sys
import json
from types import SimpleNamespace

out = Path(__file__).resolve().parent
root = out.parents[1]
sys.path[:0] = [str(root/p) for p in ("training","benchmarks","src/agents_memory_ledger/engine/semantic")]
from v4_data import file_sha, row_hashes
from reranker_prompt import sidecar_literals, pair_prefix

def load(path, sha=None):
    if sha:
        assert file_sha(path) == sha, path
    return json.loads(path.read_bytes())


def lines(path):
    with path.open("rb") as f:
        for line in f:
            yield json.loads(line)


def prompt(q,doc):
    return pair_prefix(head,readings["strict"],q)+doc+tail


head, readings, tail = sidecar_literals()
b2 = root/"training/recall/scenario-v1/b2"
b1 = root/"benchmarks/results/scenario-v1/b1"
run = root/"training/runs/judge-q3r-0.6b-20261214-b2-4060-1"
base = root.parent/"hermes-optimization/vendor/models/qwen3-reranker-0.6b"
live = root/"models/recall-lora"
lock = load(b2/"selection-lock-4060.json","0743acc9b83b43604656afaa6dafd29cd1430b02f90b1932a7e2de93ccaaae53")
prev = load(run/"manifest.json","d28a2020a1bf7d114147f81f9c925910e6c065d9378976b9384dd411e8478413")
assert hashlib.sha256(prompt("{query}","{document}").encode()).hexdigest() == prev["prompt_sha256"]["strict"]
for name, digest in (lock["local_files"] | lock["trainer_files"]).items():
    if name.endswith((".py","jdev.json","live-4060.json","features.json","selection-lock-r2.json")):
        assert file_sha(root/name) == digest, name
j = load(b1/"jdev.json")
s = load(b2/"features.json")["features"]
assert all(x["group"]=="dev" and not x["ok"] for x in j)
assert [len(j),len(s),sum(len(x["docs"]) for x in j),sum(len(x["docs"]) for x in s)] == [258,88,2521,286]
assert len({x["key"] for x in j+s})==346
reg = lock["inputs"]["registration"]["b1"]
rows = []
for lib in ("lib_10","lib_20","lib_30"):
    source = load(root.parent/("hermes-optimization/memory/recall-race/finetune/data/"+lib+".json"))
    for i,(kind,q,want) in enumerate(source["msgs"]):
        for key,content,words in source["facts"]:
            doc = content + ("\nKeywords: " + ", ".join(words) if words else "")
            rows.append((f"{lib}/{i}/{key}",int(key in want),kind,prompt(q,doc)))
v2 = [r for r in lines(root/"training/recall/task-v2/reviewed/rows.jsonl") if r["split"]=="dev"]
keywords = b2.parent/"b1/v2-keywords.jsonl"
assert file_sha(keywords)==reg["keyword_sha256"]
entries = {e["id"]:e for e in lines(keywords)}
for r in v2:
    k = entries[r["id"]]
    doc = r["fact"] + "\nKeywords: " + ", ".join([k["title"], *k["keywords"]])
    for label in ("yes","no"):
        rows.append((f"task-v2/{r['id']}/{label}",int(label=="yes"),r["kind"],prompt(r[label],doc)))
assert len(rows)==2932 and len(v2)==170 and len({d[0] for d in rows})==2932
assert [(r[0],r[1]) for r in rows]==[(z["id"],z["y"]) for z in
    load(run/"epoch-1/internal.json",prev["checkpoints"][0]["files"]["internal.json"])["scores"][:2932]]
bundles = [(r["key"],[d["key"] for d in r["docs"]],[prompt(r["q"],d["doc"]) for d in r["docs"]]) for r in j+s]
text_sha = hashlib.sha256(json.dumps([rows,bundles],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def verify_internal(tokenizer):
    ids = tokenizer([r[3] for r in rows],add_special_tokens=False,verbose=False)["input_ids"]
    dataset = [SimpleNamespace(key=k,task="judge",kind=kind,target=y,ids=t,dev=True)
               for (k,y,kind,_),t in zip(rows,ids,strict=True)]
    assert row_hashes(dataset)["dev"] == reg["encoded_rows_sha256"]["dev"]
    return ids


if __name__ == "__main__":
    print(len(rows),len(bundles),text_sha)
