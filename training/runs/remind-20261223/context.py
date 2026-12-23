"""How much the 2B judge can read at once: time and memory by length, then whether the reminder adapter still finds the message when other talk comes before it.
    python context.py <data.json> <base> <adapter>      on the 3080, beside instinct.py; prints counts"""
import json, random, sys, time
from pathlib import Path
import instinct, torch


def main(data, base, adapter):
    c = json.loads((Path(base) / "config.json").read_text()); c = c.get("text_config", c); print({k: c.get(k) for k in ("model_type", "max_position_embeddings", "num_hidden_layers", "hidden_size")}, "linear attention layers", sum("linear" in x for x in c.get("layer_types", [])))
    instinct._ADAPTERS[instinct._sha(adapter)] = 24; tok, net, yes, no, dev = instinct.judge("instinct-2b-int8", base, adapter)
    rows = json.loads(Path(data).read_bytes()); mark, end = "<Document>: ", "<|im_end|>\n<|im_start|>assistant\n"; p = rows[0]["prompt"]; head, tail = p[:p.index(mark) + len(mark)], p[p.rindex(end):]
    text = lambda r: r["prompt"][len(head):-len(tail)]; ids = lambda t: tok(t, add_special_tokens=False)["input_ids"]; rng = random.Random(0)
    talk = [t for r in rng.sample([r for r in rows if r["src"] == "new" and not r["y"]], 500) for t in ids(text(r) + "\n\n")]; asked = [r for r in rows if r["src"] == "other"]; print("talk to put before", len(talk), "tokens")

    @torch.inference_mode()
    def score(before, message):
        x = torch.tensor([ids(head) + before + ids(message + tail)], device=dev); z = net(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1].float(); return (z[yes] - z[no]).item(), x.shape[1]
    score([], "warm up")
    for n in (500, 1000, 2000, 4000, 8000, 16000, 32000, 64000):
        fill = (talk * (n // len(talk) + 1))[:n]; torch.cuda.reset_peak_memory_stats()
        try: score(fill, "x"); t = time.monotonic(); s = score(fill, "x")[1]; torch.cuda.synchronize(); print(f"{s} tokens: {time.monotonic() - t:.2f} s, peak {torch.cuda.max_memory_allocated() >> 20} MiB", flush=True)
        except torch.cuda.OutOfMemoryError: print(n, "tokens: out of memory"); torch.cuda.empty_cache(); break
    for n in (0, 500, 1000, 2000, 4000, 8000):
        got = []
        for r in asked if n < 4000 else asked[::3]:
            at = rng.randrange(max(1, len(talk) - n)); got.append((r["y"], score(talk[at:at + n], text(r))[0]))
        y, f = [s for k, s in got if k], [s for k, s in got if not k]; print(f"{n} tokens of other talk first: AUC {sum((a > b) + .5 * (a == b) for a in y for b in f) / len(y) / len(f):.3f}, at 3.00 hits {sum(s > 3 for s in y)}/{len(y)} false {sum(s > 3 for s in f)}/{len(f)}", flush=True)


main(*sys.argv[1:])
