"""Read whole question sets with INT8 Instinct 2B through one_pass.py, in one or more wordings, keeping the logits of no, yes, No, Yes.
    python ask.py <sets.json> <instinct-2b dir> <adapter.safetensors> <engine/semantic dir> <out.npz> <set[:every]> <wording> [wording ...]
Goes on where it stopped. Wordings are the instructions below; the shell and the texts are the product's."""
import json, os, sys, time
from pathlib import Path

sets, base, adapter, semantic, out, which, *names = sys.argv[1:]
os.environ.update(SEMANTIC_DB="unused.sqlite", SEMANTIC_STORE_ID="offline", SEMANTIC_DEVICE="cuda", SEMANTIC_LOG="")
sys.path[:0] = [str(Path(__file__).resolve().parent), semantic]
import numpy as np, torch
from safetensors.torch import load_file
import instinct, managed_server as server, one_pass

WORDINGS = {
    "strict": server._JUDGE_READINGS["strict"], "generic": server._JUDGE_READINGS["generic"],
    # what a search by the model asks: the note states it, not merely the same topic
    "search": "The query is a question about things said or noted before. The document is one note from memory. Judge whether the note itself states the answer or a part of it, about the same person, thing and time.",
    "part": "Given a question, retrieve the notes that hold any piece of the information needed to answer it, even when other notes are needed too.",
    "memory": "Given a question, retrieve notes from the assistant's long-term memory that answer the question.",
}
WORDS = ["no", "yes", "No", "Yes"]
name, _, every = which.partition(":"); every = int(every or 1)
stores = json.loads(Path(sets).read_text(encoding="utf-8"))[name]
model, tok = instinct._load(base)
for n in [n for n, m in model.named_modules() if n.startswith("model.layers.") and isinstance(m, torch.nn.Linear) and m.out_features >= 128]:
    model.set_submodule(n, instinct.Int8Linear(model.get_submodule(n)))
if os.environ.get("ADAPTER"):
    instinct._attach(model, load_file(adapter), 24)
tokens = tok.convert_tokens_to_ids(WORDS); assert tokens[:2] == [2083, 9405], tokens
head = model.lm_head.weight.detach()[tokens]; model.model.embed_tokens = instinct.HostLookup(model.model.embed_tokens)
model.lm_head = torch.nn.Linear(head.shape[1], 4, bias=False, dtype=head.dtype); model.lm_head.weight = torch.nn.Parameter(head, requires_grad=False); model.eval().cuda()
have = dict(np.load(out)) if Path(out).exists() else {}
start, pairs = time.time(), 0
for s in stores:
    for q in s["questions"][::every]:
        for w in names:
            key = f"{w}|{q['key']}"
            if key in have: continue
            prefix = server.pair_prefix(server._JUDGE_HEAD, WORDINGS[w], q["q"])
            z = one_pass.logits(model, tok([prefix + s["facts"][i] + server._JUDGE_TAIL for i in q["ids"]], add_special_tokens=False)["input_ids"])
            have[key] = z.cpu().numpy().astype(np.float32); pairs += len(z)
    np.savez_compressed(out, **have); print(s["store"], len(have), "readings", pairs, "pairs", round(time.time() - start), "s", flush=True)
