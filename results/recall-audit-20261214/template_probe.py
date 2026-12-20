"""Inspect public, pinned tokenizer metadata without fetching any model weights or running remote code."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

import requests
from transformers import AutoTokenizer

repo = "srpone/zoowork-instinct-reranker-0.8b"
rev = "ca19763f16090ee680b66c0964e18c1bbed3659a"
url = f"https://huggingface.co/{repo}"
with tempfile.TemporaryDirectory() as temp:
    os.environ.update(SEMANTIC_DB=str(Path(temp) / "unused.sqlite"), SEMANTIC_STORE_ID="offline")
    files = {}
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "config.json",
                 "model.safetensors.index.json", "README.md"):
        print(name, flush=True)
        res = requests.get(f"{url}/resolve/{rev}/{name}", timeout=25)
        res.raise_for_status()
        files[name] = hashlib.sha256(res.content).hexdigest()
        (Path(temp) / name).write_bytes(res.content)
    assert files["tokenizer.json"] == "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
    from agents_memory_ledger.engine.semantic import managed_server as service
    tok = AutoTokenizer.from_pretrained(temp, local_files_only=True, trust_remote_code=False)
    ids = {v: tok.encode(v, add_special_tokens=False) for v in ["yes", "Yes", " yes", " Yes", "no", "No", " no", " No"]}
    sys_msg = service._JUDGE_HEAD.split("system\n", 1)[1].split("<|im_end|>")[0]
    sample = service.pair_prefix(service._JUDGE_HEAD, service._JUDGE_READINGS["strict"], "Where is the library?")
    sample += "The library is across the street."
    rendered = tok.apply_chat_template([dict(role="system", content=sys_msg),
                                        dict(role="user", content=sample[len(service._JUDGE_HEAD):])],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False)
    names = json.loads((Path(temp) / "model.safetensors.index.json").read_bytes())["weight_map"]
    result = dict(repo=repo, revision=rev, files=files, token_ids=ids, rendered_equal=rendered==sample+service._JUDGE_TAIL,
                  tail=rendered[-65:], weights_in_index=len(names),
                  language_keys=sum("language_model." in k for k in names),
                  vision_keys=sum("visual." in k for k in names))
    print(result)
    (Path(__file__).parent / "template.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
