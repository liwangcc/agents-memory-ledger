"""Profile-managed embedding service for one pinned model. It uses the same protocol as the manual sidecar.

Localhost-only HTTP. Read-only on the fact DB. Fail-safe: any error -> HTTP 5xx, and the caller
falls back to lexical recall. No network egress (the model is loaded offline from disk).

Run:
    python server.py

Environment overrides:
    SEMANTIC_DB     path to the holographic fact store (SQLite), required
    SEMANTIC_STORE_ID   identity of that store, required
    SEMANTIC_LOG    path for the sidecar's diagnostics (default: standard output)
    SEMANTIC_MODEL  path to a local model directory (default: ./models/bge-m3)
    SEMANTIC_PORT   listen port (default: 8791)
    SEMANTIC_CACHE  vector cache directory, one per model and version (default: ./cache)
    SEMANTIC_MODEL_ID, SEMANTIC_MODEL_REV   the model and pinned version /health reports (default: bge-m3)
    SEMANTIC_DIM    the vector size the model must have; another size refuses to serve
    SEMANTIC_JUDGE_MODEL   optional: a local pinned Instinct reranker directory; with it /judge is served
    SEMANTIC_JUDGE_PROFILE instinct-2b-int8 (default), instinct-2b-bf16 or, with the packed 4B and hs, instinct-4b-int4 (chosen.py)
    SEMANTIC_JUDGE_ADAPTER required for the 2B: its 24-layer LoRA adapter file (the packed 4B has its own inside)
    SEMANTIC_DEVICE cuda, mps or cpu (default: CUDA when present, else CPU; Apple's GPU only when asked for)
    SEMANTIC_WIDE_HS local hs-rerank-1 directory: optional and for explicit searches only, but instinct-4b-int4 needs it

Endpoints:
    GET  /health                 readiness, device, indexed fact count, the store's fact count
    POST /sync                   {limit} -> index new/changed facts now (at most limit), drop deleted ones
    POST /candidates             {query, tau, limit, min_trust} -> ranked cosine candidates; {fit, message}: by hs (chosen.ranked)
    POST /embed                  {texts: [...]} -> normalized vectors
    POST /judge                  {query, ids, k, min_trust} -> for the facts in ids and the k closest by cosine:
                                 cos, its rank in the store, and the judge's reading of (query, fact) for the
                                 facts in ids and the JUDGE_NEAREST closest; with reading "generic" (and k 0),
                                 the generic reading of the facts in ids only; with {pieces, pairs} also "pieces",
                                 what /pieces answers for those sentences, read in the same pass; with {joined:
                                 [[text, a, b], ...], others, joined_pairs} also "joined", the same for texts of two
                                 sentences, number a and b of pieces + others: for the joined_pairs facts closest to
                                 the mean of the two; with {before, nearer, behind, seen} also "after": the behind
                                 facts closest to the query put after that text and not among seen, of those it brings
                                 that much closer by cosine ({closest_alone}: closest to the query without that text);
                                 "near": the cosine of the query and that text; with named {sentences, texts, skip,
                                 k} also "named": the facts, but for *skip*, whose name (named.py) one of the
                                 sentences says, at most k, each read with that sentence's text; with {choose, message,
                                 reply, left} none of that is read: of all of it "chosen" and "bars", or "busy" (chosen.py)
    POST /pieces                 {queries, k, min_trust} -> the judge's reading of the k (query, fact) pairs closest
                                 by cosine over all the queries (a long message's sentences)
    POST /wide                   {query, ids, k, min_trust} -> explicit search by a 2B without its adapter, or hs; the 4B has /judge alone
    POST /standalone             {query, cut, before?, ids?, min_trust?} -> bare-2B standalone logit; when
                                 score < cut and before/ids are given, also strict readings behind before
"""
import functools
import hashlib
import itertools
import json
import math
import os
import sqlite3
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socketserver import TCPServer
from unittest import mock

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(k, None)

SVC = Path(__file__).resolve().parent
# The managed runtime also launches this file directly with python -I.
sys.path.insert(0, str(SVC))
from power import full_speed
from reranker_prompt import pair_prefix
import chosen
import deeper
import named
import standalone
import wide_judge
DB = Path(os.environ["SEMANTIC_DB"]).resolve()
MODEL = Path(os.environ.get("SEMANTIC_MODEL", str(SVC / "models" / "bge-m3")))
CACHE = Path(os.environ.get("SEMANTIC_CACHE", str(SVC / "cache")))
PORT = int(os.environ.get("SEMANTIC_PORT", "8791"))
STORE_ID = os.environ["SEMANTIC_STORE_ID"]
MODEL_ID = os.environ.get("SEMANTIC_MODEL_ID", "bge-m3")
MODEL_REV = os.environ.get("SEMANTIC_MODEL_REV", "")
DIM = int(os.environ.get("SEMANTIC_DIM", "0"))
JUDGE = os.environ.get("SEMANTIC_JUDGE_MODEL", "")
JUDGE_ADAPTER = os.environ.get("SEMANTIC_JUDGE_ADAPTER", "")
PROFILE = os.environ.get("SEMANTIC_JUDGE_PROFILE", "instinct-2b-int8")
# shortcut: mps is asked for, never picked: one Mac (an M5) has run it; pick it by default once more have
DEVICE = os.environ.get("SEMANTIC_DEVICE", "")
# The judge reads a message and a fact together (Qwen3-Reranker's own input format) and answers with its
# yes-minus-no logit: the strict reading decides what recall shows in full and what it lists as pointers; the
# generic one is read on request only (the benchmarks ask; recall no longer does). Both texts are the ones
# memory/recall-race/round2 measured; the wrapper's constants belong to them.
_JUDGE_HEAD = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the '
               'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
_JUDGE_TAIL = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
_JUDGE_READINGS = {
    "strict": ("The query is a message from a user to their assistant; the document is a note from the assistant's "
               "memory. Decide whether the assistant needs this note to reply: it must be about the same person or "
               "thing the message is about and hold the information the message asks for. Small talk needs no note."),
    "generic": "Given a web search query, retrieve relevant passages that answer the query",
}
# How many of the closest facts the judge reads beside the block's own. CUDA: 5, read once. On the real store (130
# facts) that recalls in 0.8 s against 1.9 s for 10 read twice, showing the same facts for 18 of 20 messages; offline
# it finds as much as 10 up to 300 facts (agents-memory-ledger/tests/JUDGE-PAIRS-OFFLINE.md). Elsewhere 1: a pair costs
# seconds on a CPU.
JUDGE_NEAREST = {"cuda": 5}
_KW = "keywords: "  # the base's marker line in a fact's tags

def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    if path := os.environ.get("SEMANTIC_LOG"):
        with open(path, "a", encoding="utf-8") as out:
            out.write(line + "\n")
    else:
        print(line, flush=True)


def log_failure(operation, exc):
    # This script also runs in an isolated model runtime without the Ledger package on its import path.
    frames = traceback.extract_tb(exc.__traceback__)[-8:]
    where = " < ".join(f"{Path(f.filename).name}:{f.lineno} {f.name}" for f in reversed(frames))
    log(f"{operation}: {type(exc).__name__} at {where}")

LOCK = threading.RLock()
INDEX_LOCK = threading.Lock()
_INDEX_BATCH = 4
_INDEX_INTERVAL = 2.0
STATE = {"model": None, "device": "cpu", "dim": 0, "vecs": {}, "hashes": {}, "ready": False, "error": "",
         "judge": None, "window": None, "one_pass": None}

_TRIM_ABOVE = 512 << 20  # bytes resident before Windows is told to take pages back: serving needs about 150 MB

def release():
    """Give back what is held but not used, after loading and after every request: PyTorch's cached GPU blocks,
    and on Windows the resident pages once they pass _TRIM_ABOVE. Loading leaves 2.8 GB of them that no request
    touches again; so does a spell beside a program that filled the card, when Windows keeps this service's
    weights in RAM. With both models on an 8 GB laptop: RAM in use 2.85 -> 0.15 GB, card 2.78 -> 2.40 GB, a
    message 317 ms before and after (taking the pages back after every request made it 335 ms)."""
    try:
        if STATE["device"] == "cuda":
            import torch
            torch.cuda.empty_cache()
        if os.name == "nt":
            import ctypes
            k = ctypes.windll.kernel32
            k.GetCurrentProcess.restype = ctypes.c_void_p
            me = ctypes.c_void_p(k.GetCurrentProcess())
            info = (ctypes.c_size_t * 9)(72)  # PROCESS_MEMORY_COUNTERS, 72 bytes: [0] its size, [2] the working set
            if k.K32GetProcessMemoryInfo(me, info, 72) and info[2] > _TRIM_ABOVE:
                k.K32EmptyWorkingSet(me)
    except Exception as e:  # housekeeping never fails a request
        log_failure("release failed", e)

CLIENTS = {}  # pid -> its process handle on Windows (else None): the Hermes processes that have used this service
_CLIENTS_LOCK = threading.Lock()
_CLIENT_POLL, _CLIENT_GRACE = 5.0, 60.0  # seconds; the grace keeps the models through a restart of Hermes

def note_client(pid):
    """Remember a Hermes process that uses this service: the one that launched it (SEMANTIC_CLIENT_PID), then
    every X-Hermes-Pid a request carries. A gateway is one of them."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return
    with _CLIENTS_LOCK:
        if pid <= 0 or pid in CLIENTS:
            return
        handle = None
        if os.name == "nt":  # the handle, not the number: Windows gives a dead process's pid to the next one
            import ctypes
            k = ctypes.windll.kernel32
            k.OpenProcess.restype = ctypes.c_void_p
            handle = k.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
            if not handle:
                return
        CLIENTS[pid] = handle
        STATE["served"] = True

def _running(pid, handle):
    if os.name == "nt":
        import ctypes
        return ctypes.windll.kernel32.WaitForSingleObject(ctypes.c_void_p(handle), 0) == 0x102  # WAIT_TIMEOUT
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        pass  # it runs, as someone else
    return True

def clients_gone():
    """True once the service has had clients and none of them still runs. One nobody has used yet was started by
    hand and stays."""
    with _CLIENTS_LOCK:
        for pid in [p for p, h in CLIENTS.items() if not _running(p, h)]:
            handle = CLIENTS.pop(pid)
            if handle:
                import ctypes
                ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(handle))
        return bool(STATE.get("served")) and not CLIENTS

def leave_with_clients(srv):
    """Stop the service once every Hermes process that used it has been gone for _CLIENT_GRACE, so the models do
    not stay loaded with nobody to serve. The next session starts it again; until it is ready recall is lexical."""
    empty_since = None
    while True:
        time.sleep(_CLIENT_POLL)
        if not clients_gone():
            empty_since = None
        elif empty_since is None:
            empty_since = time.monotonic()
        elif time.monotonic() - empty_since >= _CLIENT_GRACE:
            log("every Hermes process that used this service has exited: stopping")
            return srv.shutdown()

def load_model():
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer
    dev = DEVICE or ("cuda" if torch.cuda.is_available() else "cpu")
    kw = {"torch_dtype": torch.float16} if dev == "cuda" else {}
    t0 = time.time()
    m = SentenceTransformer(str(MODEL), device=dev, model_kwargs=kw, local_files_only=True)
    if dev == "cuda":
        embeddings = getattr(getattr(m[0], "auto_model", None), "embeddings", None)
        if hasattr(embeddings, "word_embeddings"):
            from instinct import HostLookup
            embeddings.word_embeddings = HostLookup(embeddings.word_embeddings)
    dim = len(m.encode(["warmup"], normalize_embeddings=True, show_progress_bar=False)[0])  # CUDA kernel warmup
    if DIM and dim != DIM:  # not the model this profile deployed: its vectors must never reach the index
        STATE.update(dim=dim, error=f"the model returns {dim}-dimensional vectors, expected {DIM}")
        log(STATE["error"])
        return
    STATE.update(model=m, device=dev, dim=dim, ready=True)
    log(f"model loaded in {time.time()-t0:.1f}s")
    vf, hf = CACHE / "vectors.npz", CACHE / "hashes.json"
    if vf.exists() and hf.exists():
        try:
            data = np.load(vf)
            STATE["vecs"] = {int(k): data[k] for k in data.files if data[k].shape == (dim,)}
            hashes = {int(k): v for k, v in json.loads(hf.read_text(encoding="utf-8")).items()}
            STATE["hashes"] = {k: v for k, v in hashes.items() if k in STATE["vecs"]}  # another size: made again
            log(f"cache loaded: {len(STATE['vecs'])} vectors")
        except Exception as e:
            log_failure("cache load failed, rebuilding", e)
            STATE["vecs"], STATE["hashes"] = {}, {}

def _judge_digest(adapter):
    if not adapter:
        return None
    weights = Path(adapter)
    if weights.is_dir():
        weights = weights / "adapter_model.safetensors"
    with weights.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_judge():
    """The optional Instinct 2B CUDA judge. Any failure leaves /judge unserved."""
    STATE["judge_adapter_sha256"] = None
    if not JUDGE:
        return
    try:
        import torch
        t0 = time.time()
        dev = DEVICE or ("cuda" if torch.cuda.is_available() else "cpu")
        if dev != "cuda":
            raise ValueError("Instinct requires CUDA")
        import instinct
        import one_pass
        if PROFILE not in instinct.BATCH:
            raise ValueError(f"Unsupported judge profile: {PROFILE}")
        STATE["window"] = instinct.BATCH[PROFILE]
        picker = chosen.load(os.environ["SEMANTIC_WIDE_HS"], instinct.PACKED) if PROFILE == chosen.PROFILE else None
        STATE["judge"] = instinct.judge(PROFILE, JUDGE, JUDGE_ADAPTER)
        STATE["judge_adapter_sha256"] = instinct.PACKED if picker else _judge_digest(JUDGE_ADAPTER)
        STATE["one_pass"] = one_pass
        one_pass.keep(STATE["judge"][1], _instruction())
        _check_one_pass()  # of the readings as they are: before the scale
        knots = instinct.SCALE.get(STATE["judge_adapter_sha256"])
        STATE.update(scale=functools.partial(instinct.on_scale, knots) if knots else None, picker=picker)
        log(f"{PROFILE} loaded in {time.time()-t0:.1f}s")
    except Exception as e:
        STATE.update(judge=None, window=None, one_pass=None, judge_adapter_sha256=None, scale=None, picker=None)
        log_failure(f"judge unavailable{f' ({e})' if isinstance(e, chosen.Unfit) else ''}", e)

def _instruction():
    """The tokens every pair of the strict reading starts with, whatever the message."""
    texts = [pair_prefix(_JUDGE_HEAD, _JUDGE_READINGS["strict"], query) for query in ("a", "。")]
    pairs = zip(*STATE["judge"][0](texts, add_special_tokens=False)["input_ids"])
    return [a for a, _ in itertools.takewhile(lambda pair: pair[0] == pair[1], pairs)]


def _check_one_pass():
    """Read three pairs in one pass and one at a time. A Transformers release that changes the model's modules, or a
    card that cannot do it, keeps the batches below: slower, the same readings."""
    texts = [pair_prefix(_JUDGE_HEAD, _JUDGE_READINGS["strict"], "warmup") + "warmup " * n + _JUDGE_TAIL
             for n in (1, 80, 9)]
    quick = _judge_whole(texts)
    kept, STATE["one_pass"] = STATE["one_pass"], None
    alone = [_judge_whole([text])[0] for text in texts]
    if max(abs(a - b) for a, b in zip(quick, alone)) < 0.5:  # BF16 alone: up to 0.27 between the two
        STATE["one_pass"] = kept
    elif kept:
        log("the one-pass reader disagrees with Transformers: reading in batches")

def judge_scores(query, docs, reading="strict"):
    """{reading: [yes-minus-no logit per doc]}, in one reading. Reading every pair twice took half the judge's time
    on the real store (1.9 s -> 1.0 s)."""
    _, model, _, _, device = STATE["judge"]
    prefix = pair_prefix(_JUDGE_HEAD, _JUDGE_READINGS[reading], query)
    texts = [prefix + d + _JUDGE_TAIL for d in docs]
    # CUDA is quickest with every pair in one call. Elsewhere the tokens are the cost (a CPU: 34 pairs 19 s -> 8.6 s).
    # Hybrid linear-attention caches (Qwen3.5) cannot repeat the shared prefix across documents.
    layers = getattr(getattr(model, "config", None), "layer_types", ()) or ()
    if device == "cuda" or len(texts) < 2 or "linear_attention" in layers:
        flat = _judge_whole(texts)
    else:
        flat = _judge_shared(texts)
    return {reading: flat}

def _judge_whole(texts, alike=None):
    """The logit of each text: in one pass (one_pass.py), or in microbatches that keep the common left padding.
    *alike*: how many of the texts, in turn, start with the same words; without it they all do."""
    tok, model, yes, no, dev = STATE["judge"]
    scale = STATE.get("scale") if any(p.enabled for p in getattr(model, "recall_projections", ())) else None
    if STATE["one_pass"]:
        try:
            ids = tok(texts, add_special_tokens=False)["input_ids"]
            if alike:
                ids = [ids[end - n:end] for n, end in zip(alike, itertools.accumulate(alike))]
            logits = STATE["one_pass"].logits(model, ids)
            values = (logits[:, yes] - logits[:, no]).tolist()
            return scale(values) if scale else values
        except Exception as e:  # the pairs are still read, now and from now on
            if STATE.get("picker"):  # not by the 4B, which takes five seconds and more for that: chosen.py
                raise
            STATE["one_pass"] = None
            log_failure("one-pass reading failed, reading in batches", e)
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    logits = _last_logits(model, enc, dev, STATE["window"])
    values = (logits[:, yes] - logits[:, no]).tolist()
    return scale(values) if scale else values


def _last_logits(model, enc, dev, window):
    import torch
    count, length = enc["input_ids"].shape
    step = min(window, max(1, window * 512 // length)) if window else count
    with torch.inference_mode():
        outputs = []
        for i in range(0, count, step):
            batch = {k: v[i:i + step] for k, v in enc.items()}
            if len(batch["attention_mask"]) == 1:  # Transformers 5.8 lets the padding of a lone row into the reading
                real = int(batch["attention_mask"].sum())
                batch = {k: v[:, -real:] for k, v in batch.items()}
            batch = {k: v.to(dev) for k, v in batch.items()}
            outputs.append(model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1].float())
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs)


def _judge_shared(texts):
    """The same logits (in float32 equal to 1e-5), with the tokens every text starts with read once: the pairs of
    one reading share the instruction and the message, about two thirds of each text."""
    import torch
    tok, model, yes, no, dev = STATE["judge"]
    rows = tok(texts, add_special_tokens=False)["input_ids"]
    shortest = min(map(len, rows))
    shared = next((i for i in range(shortest - 1) if any(r[i] != rows[0][i] for r in rows)), shortest - 1)
    ends = [len(r) - shared for r in rows]
    rest = torch.full((len(rows), max(ends)), tok.pad_token_id)  # padded on the right: no real token reads a pad
    for at, r in enumerate(rows):
        rest[at, :ends[at]] = torch.tensor(r[shared:])
    with torch.inference_mode():
        past = model(torch.tensor([rows[0][:shared]], device=dev), use_cache=True).past_key_values
        past.batch_repeat_interleave(len(rows))
        hidden = model.model(rest.to(dev), past_key_values=past, use_cache=False).last_hidden_state
        last = hidden[torch.arange(len(rows), device=dev), torch.tensor(ends, device=dev) - 1]
        logits = model.lm_head(last).float()
    return (logits[:, yes] - logits[:, no]).tolist()

def judge_doc(content, tags):
    """The fact as the judge reads it: its text, then its keywords (the other ways someone asks for it)."""
    tags = tags or ""
    keywords = tags[len(_KW):] if tags.startswith(_KW) else tags.rpartition("\n" + _KW)[2] if "\n" + _KW in tags else ""
    return f"{content or ''}\nKeywords: {keywords}" if keywords else (content or "")

def save_cache():
    import numpy as np
    vectors = CACHE / "vectors.npz"
    hashes = CACHE / "hashes.json"
    vector_part = vectors.with_suffix(".partial")
    hash_part = hashes.with_suffix(".partial")
    with vector_part.open("wb") as stream:
        np.savez(stream, **{str(k): v for k, v in STATE["vecs"].items()})
    hash_part.write_text(json.dumps({str(k): v for k, v in STATE["hashes"].items()}), encoding="utf-8")
    vector_part.replace(vectors)
    hash_part.replace(hashes)

def fact_hash(content, tags):
    return hashlib.sha256(((content or "") + "\x00" + (tags or "")).encode("utf-8")).hexdigest()[:16]

def read_facts(ids=None):
    if not DB.is_file() or ids is not None and not ids:
        return []
    sql = "SELECT fact_id, content, tags, trust_score FROM facts"
    if ids is not None:
        sql += f" WHERE fact_id IN ({','.join('?' * len(ids))})"
    con = sqlite3.connect(f"{DB.as_uri()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute(sql, ids or ())]
    finally:
        con.close()


def fact_count():
    if not DB.is_file():
        return 0
    con = sqlite3.connect(f"{DB.as_uri()}?mode=ro", uri=True)
    try:
        return con.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
    finally:
        con.close()

def _encode_batch(texts):
    # Keep ordinary BGE requests at the original batch size, even on INT8. Limit unusually long index rows.
    if not STATE["window"] or not texts:
        return 16
    width = max(len(text.encode("utf-8")) for text in texts) + 2
    return min(16, max(1, 8192 // width))


def sync(limit=None, *, background=False):
    """Embed new or changed facts (at most `limit` of them) and drop deleted ones.
    Returns (facts, embedded, remaining): the store's rows, vectors made now, facts still without a current one."""
    import numpy as np
    # One index writer at a time. Read SQLite and save the cache outside the inference lock.
    with INDEX_LOCK:
        facts = read_facts()
        live = {f["fact_id"] for f in facts}
        deleted = (STATE["vecs"].keys() | STATE["hashes"].keys()) - live
        stale = [(f, fact_hash(f["content"], f["tags"])) for f in facts]
        stale = [(f, h) for f, h in stale if STATE["hashes"].get(f["fact_id"]) != h or f["fact_id"] not in STATE["vecs"]]
        batch = stale if limit is None else stale[:limit]
        if not (batch or deleted) or not LOCK.acquire(blocking=not background):
            return facts, 0, len(stale)
        try:
            if batch:
                texts = [(f["content"] or "") + " " + (f.get("tags") or "") for f, _ in batch]
                vecs = STATE["model"].encode(texts, normalize_embeddings=True, batch_size=_encode_batch(texts),
                                             show_progress_bar=False)
                for (f, h), v in zip(batch, vecs):  # the hash only once the vector exists
                    STATE["vecs"][f["fact_id"]] = np.asarray(v, dtype=np.float32)
                    STATE["hashes"][f["fact_id"]] = h
            for fid in deleted:
                STATE["vecs"].pop(fid, None)
                STATE["hashes"].pop(fid, None)
        finally:
            LOCK.release()
        save_cache()
        return facts, len(batch), len(stale) - len(batch)


def index_in_background(stop):
    while not stop.wait(_INDEX_INTERVAL):
        try:
            sync(_INDEX_BATCH, background=True)
            if named.health(STATE, PROFILE)["named"]:  # so that no message waits for the names of a whole store
                named_index().hits(read_facts(), ())
        except Exception as e:
            log_failure("background index error", e)


def current_vector(fact):
    fid = fact["fact_id"]
    vector = STATE["vecs"].get(fid)
    if vector is not None and STATE["hashes"].get(fid) == fact_hash(fact["content"], fact["tags"]):
        return vector
    return None


def sync_and_candidates(query, tau, limit, min_trust):
    import numpy as np
    facts, embedded, _ = sync()
    with LOCK:
        m = STATE["model"]
        qv = np.asarray(m.encode([query], normalize_embeddings=True, show_progress_bar=False)[0], dtype=np.float32)
        out = []
        for f in facts:
            fid = f["fact_id"]
            if f["trust_score"] < min_trust:
                continue
            vector = current_vector(f)
            if vector is None:
                continue
            cos = float(vector @ qv)
            if cos >= tau:
                out.append({"fact_id": fid, "cos": round(cos, 4)})
        out.sort(key=lambda x: -x["cos"])
        return out[:limit], embedded, len(facts)

def score_ids(query, ids, min_trust):
    """Second pass over a fixed shortlist. No query embedding, cosine scan or nearest-neighbour ranking."""
    ids = list(dict.fromkeys(ids))
    rows = {f["fact_id"]: f for f in read_facts(ids) if f["trust_score"] >= min_trust}
    picked = [fid for fid in ids if fid in rows]
    if not picked:
        return []
    docs = [judge_doc(rows[fid]["content"], rows[fid]["tags"]) for fid in picked]
    with LOCK:
        scores = judge_scores(query, docs)["strict"]
    return [{"fact_id": fid, "strict": score} for fid, score in zip(picked, scores, strict=True)]


def _vectors(texts):
    import numpy as np
    return np.asarray(STATE["model"].encode(texts, normalize_embeddings=True, show_progress_bar=False,
                                            batch_size=_encode_batch(texts)), dtype=np.float32)


def _pair(query, fact):
    return pair_prefix(_JUDGE_HEAD, _JUDGE_READINGS["strict"], query) + judge_doc(fact["content"], fact["tags"]) + _JUDGE_TAIL


def _cosines(vector, facts, min_trust):
    """{fact id: how close it is to the text *vector* belongs to}, of the trusted facts."""
    cos = {f["fact_id"]: float(held @ vector) for f in facts
           if f["trust_score"] >= min_trust and (held := current_vector(f)) is not None}
    return {fid: c for fid, c in cos.items() if math.isfinite(c)}


def _place(cos, facts, ids, k, nearest):
    """For the text *cos* belongs to: the facts in *ids* and the *k* closest, as rows with their cosine and their rank
    among the trusted facts (0 = closest); and which of them the judge reads: *ids* and the *nearest* closest."""
    order = sorted(cos, key=cos.get, reverse=True)
    rank, known = {fid: n for n, fid in enumerate(order)}, {f["fact_id"] for f in facts}
    picked = list(dict.fromkeys([i for i in ids if i in known] + order[:k]))
    return ([{"fact_id": i, "cos": cos.get(i), "rank": rank.get(i)} for i in picked],
            [i for i in picked if i in ids or i in order[:nearest]])


def _scored(rows, reading, scores):
    return [{**r, **({reading: scores[r["fact_id"]]} if r["fact_id"] in scores else {})} for r in rows]


def rank_and_judge(query, ids, k, min_trust, reading="strict", *, wide=False):
    """The facts in *ids* and the *k* closest by cosine, each with its cosine and its rank among the store's trusted
    facts (0 = closest); the ones the judge read also with its *reading*: the strict one reads the facts in ids and
    the JUDGE_NEAREST closest, the generic one the facts in ids only. A fact without a vector yet has no cosine and no
    rank."""
    facts = read_facts()
    with LOCK:
        by_id = {f["fact_id"]: f for f in facts}
        # The judge reads the block and the JUDGE_NEAREST closest; the other close facts go out with their cosine,
        # for the wrapper's pointers.
        rows, read = _place(_cosines(_vectors([query])[0], facts, min_trust), facts, ids, k,
                            JUDGE_NEAREST.get(STATE["device"], 1) if reading == "strict" else 0)
        docs = {r["fact_id"]: judge_doc(by_id[r["fact_id"]]["content"], by_id[r["fact_id"]]["tags"]) for r in rows}
        if wide:
            picked = [i for i in docs if by_id[i]["trust_score"] >= min_trust]
            read, values = wide_judge.score(STATE, query, picked, [docs[i] for i in picked], judge_scores)
            return [{"fact_id": i, "strict": s} for i, s in zip(read, values, strict=True)], len(picked)
        scores = dict(zip(read, judge_scores(query, [docs[i] for i in read], reading)[reading])) if read else {}
        return _scored(rows, reading, scores), len(facts)


def _held_and_cosines(vectors, facts, min_trust):
    """The trusted facts that have a vector, and the cosine of each of *vectors* with each of them."""
    import numpy as np
    held = [(f, v) for f in facts if f["trust_score"] >= min_trust and (v := current_vector(f)) is not None]
    return held, vectors @ np.stack([v for _, v in held]).T if held and len(vectors) else np.zeros((0, 0))


def _closest_pairs(vectors, facts, k, min_trust):
    """The *k* (query, fact) pairs closest by cosine over all the queries *vectors* belong to, closest first: each as
    (the query's index, the fact's rank for that query, the fact)."""
    import numpy as np
    held, cos = _held_and_cosines(vectors, facts, min_trust)
    if not cos.size or k < 1:
        return []
    rows = [(float(cos[q, i]), q, rank, held[i][0]) for q in range(len(vectors))
            for rank, i in enumerate(np.argsort(-cos[q], kind="stable")[:k])]
    return [r[1:] for r in sorted((r for r in rows if math.isfinite(r[0])), key=lambda r: (-r[0], r[1], r[2]))[:k]]


def _closest_joined(vectors, joined, facts, k, min_trust):
    """The *k* facts closest to two sentences, by the mean of the two's *vectors*, each fact once and with the two it is
    closest to: as _closest_pairs, the index that of the text in *joined*."""
    import numpy as np
    if not joined or k < 1:
        return []
    two = np.stack([vectors[a] + vectors[b] for _, a, b in joined])
    held, cos = _held_and_cosines(two / np.linalg.norm(two, axis=1, keepdims=True), facts, min_trust)
    if not cos.size:
        return []
    cos = np.where(np.isfinite(cos), cos, -np.inf)
    at, best = cos.argmax(axis=0), cos.max(axis=0)
    return [(int(at[i]), int((cos[at[i]] > best[i]).sum()), held[i][0])
            for i in np.argsort(-best, kind="stable")[:k] if math.isfinite(best[i])]


def _piece_rows(pairs, scores):
    return [{"query": q, "fact_id": f["fact_id"], "rank": rank, "strict": s}
            for (q, rank, f), s in zip(pairs, scores, strict=True)]


def judge_pieces(queries, k, min_trust):
    """The *k* (query, fact) pairs closest by cosine over all of *queries*, read in one batch: rows of query (its
    index), fact_id, rank (among the facts for that query, 0 = closest) and strict."""
    facts = read_facts()
    with LOCK:
        pairs = _closest_pairs(_vectors(queries), facts, k, min_trust) if queries else []
        return _piece_rows(pairs, _judge_whole([_pair(queries[q], f) for q, _, f in pairs])) if pairs else []


def _read_groups(groups):
    """The strict readings of several (query, facts) at once, in one pass where the judge can: a list for each."""
    texts = [_pair(query, f) for query, some in groups for f in some]
    scores = iter(_judge_whole(texts, [len(some) for _, some in groups if some]) if texts else [])
    return [list(itertools.islice(scores, len(some))) for _, some in groups]


def judge_message(query, ids, k, min_trust, pieces=(), pairs=0, joined=(), others=(), joined_pairs=0,
                  before="", nearer=0.0, behind=0, seen=(), alone=False, names=None, read_by=None):
    """rank_and_judge for a message, and at once, since a pass of the judge has a price whatever it reads: judge_pieces
    for its sentences, and the reading, after *before*, a text the message follows, of the *behind* facts closest to the
    two together (*alone*: to the message), but for the ones *seen*, where that text brings a fact at least *nearer*
    closer; and the facts whose name a sentence says, each with that sentence (*names*: named.groups). (The message's
    rows, the store's facts, {"pieces": the sentences' rows, "joined": those of two in a row, when *joined* gives their
    texts, each with the numbers of its two among *pieces* and *others*, "after": the rows after *before*, when there
    is one, "near": how close the message is to that text, and "named": the rows for *names*, when given}.)"""
    facts, follows, most = read_facts(), f"{before}\n{query}", JUDGE_NEAREST.get(STATE["device"], 1)
    by_id = {f["fact_id"]: f for f in facts}
    hits = named_index().hits(facts, names[0], names[2], wait=False) if names else {}  # no model runs for it
    with LOCK:
        vectors = _vectors([query, *pieces, *others, *([before, follows] if before else [])])
        cos = _cosines(vectors[0], facts, min_trust)
        rows, read = _place(cos, facts, ids, k, most)
        beside = {"pieces": (pieces, _closest_pairs(vectors[1:len(pieces) + 1], facts, pairs, min_trust))}
        if joined:
            beside["joined"] = ([text for text, _, _ in joined],
                                _closest_joined(vectors[1:], joined, facts, joined_pairs, min_trust))
        beside = {name: (texts, sorted(near, key=lambda pair: pair[0])) for name, (texts, near) in beside.items()}
        both = (cos if alone else _cosines(vectors[-1], facts, min_trust)) if before else {}
        order = sorted(both, key=both.get, reverse=True)
        after = [{"fact_id": i, "cos": both[i], "rank": n} for n, i in enumerate(order) if i not in seen][:behind]
        after = [r for r in after if r["fact_id"] in cos and r["cos"] - cos[r["fact_id"]] >= nearer]
        held = {(query, i) for i in read} | {(texts[q], f["fact_id"]) for texts, near in beside.values() for q, _, f in near}
        said_by = _named(names, hits, by_id, cos, held, (query, *pieces, *others), vectors) if hits else []
        whole, said, *parts = (read_by or _read_groups)([(query, [by_id[i] for i in read]), (follows, [by_id[r["fact_id"]] for r in after]), *(
            (texts[q], [f for _, _, f in some]) for texts, near in beside.values()
            for q, some in itertools.groupby(near, key=lambda pair: pair[0])),
            *((names[1][at], some) for at, some in said_by)])
        scores = itertools.chain(*parts)
        told = {name: _piece_rows(near, itertools.islice(scores, len(near))) for name, (_, near) in beside.items()}
        if before:
            told["after"] = [{**r, "strict": s} for r, s in zip(after, said, strict=True)]
            told["near"] = float(vectors[0] @ vectors[-2])
        if names:
            told["named"] = [{"query": at, "fact_id": f["fact_id"], "strict": next(scores)}
                             for at, some in said_by for f in some]
        return _scored(rows, "strict", dict(zip(read, whole))), len(facts), told


def _spans(text):
    """Where the pieces of the judge's vocabulary begin and end in *text*. Under LOCK: a tokenizer that two threads use
    at once fails in the one that is reading for a message."""
    with LOCK:
        cut = STATE["judge"][0].backend_tokenizer.encode(text, add_special_tokens=False)
    return [(a, b) for a, b in cut.offsets if b > a]


def named_index():
    """The names of the store's facts (named.py), made for the judge that is loaded."""
    if STATE.get("named") is None:
        STATE["named"] = named.Index(_spans)
    return STATE["named"]


def _named(names, hits, by_id, cos, read, held, vectors):
    """named.groups for the trusted facts among *hits* but for the pairs in *read*; *held*: the texts that *vectors* belong
    to, and *cos* has every trusted fact with a vector. Under LOCK."""
    hits = {i: said for i, said in hits.items() if i in cos}
    place = {text: vectors[i] for i, text in reversed(list(enumerate(held)))}
    lacking = sorted({names[0][at] for said in hits.values() for _, at, _ in said} - place.keys())
    place.update(zip(lacking, _vectors(lacking)) if lacking else ())
    near = lambda at, i: float(place[names[0][at]] @ current_vector(by_id[i]))
    return named.groups(names, hits, by_id, near, read)


def check_standalone(query, cut, before="", ids=(), min_trust=0.3):
    """Bare-2B standalone reading under LOCK, and strict readings behind *before* (adapter restored) if under *cut*."""
    with LOCK:
        val = standalone.score(STATE, query, _JUDGE_HEAD, _JUDGE_TAIL)
        if before and ids and val < cut:
            return val, score_ids(f"{before}\n{query}", ids, min_trust)
        return val, None


class Server(ThreadingHTTPServer):
    def server_bind(self):
        """As service.py's: without HTTPServer's look-up of the host's name, which on macOS can take half a minute."""
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # verify store identity and send work over the same connection
    disable_nagle_algorithm = True  # an answer goes out as head and body: the second would wait for the first's receipt
    used = False  # whether a model ran for a request on this connection

    def finish(self):
        """What a connection's requests leave is given back when it closes: between two of them the next would wait."""
        super().finish()
        if self.used:
            release()

    def _send(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        note_client(self.headers.get("X-Hermes-Pid"))
        if self.path == "/health":
            try:
                facts = fact_count()
            except sqlite3.Error:
                facts = None  # the store is missing or unreadable: say so instead of failing the probe
            self._send(200, {"ok": STATE["ready"], "model": MODEL_ID, "revision": MODEL_REV, "dim": STATE["dim"],
                             "device": STATE["device"], "facts_indexed": len(STATE["vecs"]), "facts": facts,
                             "error": STATE["error"], "store_id": STORE_ID, "judge": STATE["judge"] is not None,
                             "judge_profile": PROFILE if STATE["judge"] is not None else None,
                             "judge_adapter_sha256": STATE.get("judge_adapter_sha256"),
                             **wide_judge.health(STATE), **standalone.health(STATE, PROFILE),
                             **named.health(STATE, PROFILE), **deeper.health(STATE, PROFILE)})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        note_client(self.headers.get("X-Hermes-Pid"))
        try:
            n = int(self.headers.get("Content-Length", 0))
            if not 0 <= n <= 1_048_576:
                return self._send(413, {"error": "request too large"})
            req = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            return self._send(400, {"error": "bad json"})
        if not STATE["ready"]:
            return self._send(503, {"error": "model not ready", "detail": STATE["error"]})
        ran, turn = True, None  # whether a model, for this request; chosen.entered
        try:
            if self.path == "/candidates":
                t0 = time.time()
                cands, embedded, total = sync_and_candidates(
                    str(req.get("query", "")), float(req.get("tau", 0.55)),
                    int(req.get("limit", 8)), float(req.get("min_trust", 0.3)))
                if req.get("fit") and STATE.get("picker"):
                    cands = chosen.ranked(globals(), str(req["message"]), cands, float(req["fit"]))
                self._send(200, {"candidates": cands, "embedded": embedded, "facts": total,
                                 "ms": round((time.time() - t0) * 1000, 1)})
            elif self.path == "/wide":
                if not STATE.get("wide_profile"):
                    return self._send(404, {"error": "no wide judge"})
                ids, k = [int(i) for i in req["ids"]], int(req["k"])
                if len(ids) > 27 or not 0 <= k <= 60:
                    return self._send(400, {"error": "invalid wide pool"})
                out, count = rank_and_judge(str(req["query"]), ids, k, float(req["min_trust"]), wide=True)
                self._send(200, {"facts": out, "pool": count, "judge_profile": STATE["wide_profile"],
                                 "judge_adapter_sha256": None, **wide_judge.health(STATE)})
            elif self.path == "/standalone":
                if not standalone.health(STATE, PROFILE)["standalone"]:
                    return self._send(404, {"error": "no standalone judge"})
                query, cut = str(req.get("query", "")), float(req.get("cut", 0.0))
                before, ids = str(req.get("before") or ""), [int(i) for i in req.get("ids") or []]
                min_trust = float(req.get("min_trust", 0.3))
                if not math.isfinite(cut) or len(ids) > 32:
                    return self._send(400, {"error": "invalid standalone request"})
                val, rows = check_standalone(query, cut, before, ids, min_trust)
                self._send(200, {"score": val, **({"facts": rows} if rows is not None else {})})
            elif self.path == "/judge":
                if STATE["judge"] is None:
                    return self._send(404, {"error": "no judge model"})
                t0 = time.time()
                ids = [int(i) for i in req.get("ids") or []]
                reading = str(req.get("reading") or "strict")
                if reading not in _JUDGE_READINGS:
                    return self._send(400, {"error": "unknown judge reading"})
                query, k = str(req.get("query", "")), int(req.get("k", 10))
                min_trust, beside = float(req.get("min_trust", 0.3)), {}
                pieces, pairs = [str(q) for q in req.get("pieces") or []], int(req.get("pairs", 0))
                joined = [(str(text), int(a), int(b)) for text, a, b in req.get("joined") or []]
                names = named.wanted(req.get("named") if named.health(STATE, PROFILE)["named"] else None)
                others, joined_pairs = [str(q) for q in req.get("others") or []], int(req.get("joined_pairs", 0))
                count, pool = len(pieces) + len(others), []
                choose = {"read_by": functools.partial(chosen.gather, pool)} if req.get("choose") and STATE.get("picker") else {}
                if (count > 32 or not 0 <= pairs <= 10 or not 0 <= joined_pairs <= 10 or len(joined) > 31
                        or any(not (0 <= a < count and 0 <= b < count) for _, a, b in joined)):
                    return self._send(400, {"error": "too many pieces"})
                if choose and not (turn := chosen.entered(req)):
                    return self._send(200, {"busy": True})
                if req.get("scores_only") is True and k == 0 and reading == "strict":
                    out, total = score_ids(query, ids, min_trust), fact_count()
                elif reading == "strict" and (pieces or joined or names or choose or req.get("before")):
                    alone = (query, ids, k, min_trust, pieces, pairs, joined, others, joined_pairs)
                    after = (str(req.get("before") or ""), float(req.get("nearer", 0)), int(req.get("behind", 0)),
                             {int(i) for i in req.get("seen") or ()}, req.get("closest_alone") is True)
                    tries = [(after, names), (after, None), ((), None)] if after[0] else [((), names), ((), None)]
                    for more, said in tries[not names:]:  # what fails for a name, or after the reply, leaves the rest
                        try:
                            out, total, beside = judge_message(*alone, *more, **({"names": said} if said else {}), **choose)
                            break
                        except Exception as e:  # and what fails in the sentences, the whole message's facts
                            log_failure("names not read" if said else "not read after the reply" if more
                                        else "sentences not read", e)
                    else:
                        (out, total), beside["pieces"] = rank_and_judge(query, ids, k, min_trust), []
                else:
                    out, total = rank_and_judge(query, ids, k, min_trust, reading)
                beside = chosen.answer(globals(), req, pool, out) if choose else beside
                self._send(200, {"facts": out, **beside, "embedded": 0, "total": total, "judge_profile": PROFILE,
                                 "judge_adapter_sha256": STATE.get("judge_adapter_sha256"),
                                 "ms": round((time.time() - t0) * 1000, 1)})
            elif self.path == "/deeper":
                if not deeper.health(STATE, PROFILE)["deeper"]:
                    return self._send(404, {"error": "no deeper look"})
                self._send(200, {**deeper.answer(globals(), req), "judge_profile": PROFILE,
                                 "judge_adapter_sha256": STATE.get("judge_adapter_sha256")})
            elif self.path == "/pieces":
                if STATE["judge"] is None:
                    return self._send(404, {"error": "no judge model"})
                queries, k = [str(q) for q in req["queries"]], int(req["k"])
                if len(queries) > 32 or not 0 <= k <= 10:
                    return self._send(400, {"error": "too many pieces"})
                self._send(200, {"facts": judge_pieces(queries, k, float(req["min_trust"]))})
            elif self.path == "/sync":
                t0 = time.time()
                limit = req.get("limit")
                facts, embedded, remaining = sync(int(limit) if limit is not None else None)
                ran = embedded > 0
                self._send(200, {"embedded": embedded, "remaining": remaining, "facts": len(facts),
                                 "facts_indexed": len(STATE["vecs"]), "ms": round((time.time() - t0) * 1000, 1)})
            elif self.path == "/embed":
                import numpy as np
                with LOCK:
                    texts = req.get("texts", [])
                    vs = STATE["model"].encode(texts, normalize_embeddings=True, batch_size=_encode_batch(texts),
                                               show_progress_bar=False)
                self._send(200, {"vectors": np.asarray(vs).tolist()})
            else:
                self._send(404, {"error": "not found"})
        except Exception as e:
            log_failure("request error", e)
            self._send(*(200, {"busy": True}) if turn and chosen.no_room(e) else (500, {"error": "sidecar request failed"}))
        finally:
            if turn:
                turn.release()
            if ran:
                self.used = True

    def log_message(self, fmt, *args):
        pass

def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    log(f"starting on port {PORT}" + ("" if full_speed() else ", slowed by Windows' power throttling"))
    with Server(("127.0.0.1", PORT), Handler) as srv:
        import torch.nn.init
        # transformers 5 draws random weights for half-precision layers it has just loaded and throws them away: 7 s
        with mock.patch.object(torch.nn.init, "_no_grad_normal_", lambda tensor, *_, **__: tensor, create=True):
            load_model()
            load_judge()
            wide_judge.load(STATE, os.environ.get("SEMANTIC_WIDE_HS"), PROFILE, bool(JUDGE), log_failure)
        release()
        note_client(os.environ.get("SEMANTIC_CLIENT_PID"))
        threading.Thread(target=leave_with_clients, args=(srv,), daemon=True).start()
        stop_index = threading.Event()
        if STATE["ready"] and (STATE["judge"] is not None or STATE.get("wide_profile")):
            threading.Thread(target=index_in_background, args=(stop_index,), daemon=True).start()
        log(f"listening on 127.0.0.1:{srv.server_port}")
        try:
            srv.serve_forever()
        finally:
            stop_index.set()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log_failure("sidecar stopped", exc)
        sys.exit(1)
