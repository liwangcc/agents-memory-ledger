"""Optional wide search in the isolated model runtime. The HTTP server owns the inference lock."""
import hashlib
import math
from pathlib import Path

HS = "hs-rerank-1"
INSTINCT = ("instinct-2b-bf16", "instinct-2b-int8")
# hindsight-ai/hs-rerank-1 at 6bc7caf42bfcd5873ed76309cd0785cb1f550f51, MIT. See NOTICE.
_FILES = {
    "config.json": "e251098b9dd6498b2086bb1c21934a755cb41459001b80ffc19b9a6d9c030747",
    "model.safetensors": "4a3b0d9a505dd9fe810bfa411e23a45c33d6c6d5801e1b680f390edea7db2782",
    "tokenizer_config.json": "57a9e0f1129870478cb711c8a0b3734f04a1b8467d54ffe71563c2a1c7cd4589",
    "tokenizer.json": "609d8f4c067cd3950f88594c5a802616cea245823836ef5848ee4fc40aab5b6f",
}


class CrossEncoder:
    """FP32, no activation or date prefix. The only supported checkpoints are the pinned local one and *taught*, where the
    caller has one: {file: SHA-256}, too."""

    def __init__(self, directory, device, taught=None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        root = Path(directory)
        found = {}
        for name in _FILES:
            with (root / name).open("rb") as f:
                found[name] = hashlib.file_digest(f, "sha256").hexdigest()
        if found not in (_FILES, taught):
            raise ValueError("Unexpected hs-rerank-1 file")
        self.weights = found["model.safetensors"]
        if any((root / name).exists() for name in ("adapter_config.json", "added_tokens.json", "special_tokens_map.json")):
            raise ValueError("Ambiguous hs-rerank-1 directory")
        options = dict(local_files_only=True, trust_remote_code=False)
        self.tokenizer = AutoTokenizer.from_pretrained(root, **options)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            root, dtype=torch.float32, use_safetensors=True, **options).to(device).eval()
        self.device = device

    def __call__(self, query, docs):
        import torch
        scores = []
        with torch.inference_mode():
            for i in range(0, len(docs), 16):
                batch = docs[i:i + 16]
                tokens = self.tokenizer([query] * len(batch), batch, padding=True, truncation=True,
                                        max_length=8192, return_tensors="pt")
                scores.extend(self.model(**tokens.to(self.device)).logits[:, 0].tolist())
        return scores


def load(state, path, profile, judge_configured, log_failure):
    state["wide_profile"] = state["hs"] = None
    if judge_configured:
        if profile not in INSTINCT or not state["judge"] or not state.get("judge_adapter_sha256"):
            return
        if not path:
            state["wide_profile"] = profile
            return
    if path and state["device"] in ("cpu", "cuda"):
        try:
            hs = CrossEncoder(path, state["device"])
            _checked(hs("warmup", ["warmup"]), 1)
        except Exception as exc:
            log_failure("hs-rerank-1 unavailable", exc)
            return
        state.update(hs=hs, wide_profile=profile if judge_configured else HS)


def health(state):
    profile = state.get("wide_profile")
    return {"wide_profile": profile, "wide_adapter_sha256": None,
            "wide_prefilter": HS if profile in INSTINCT and state.get("hs") else None}


def _checked(values, count):
    if len(values) != count or not all(map(math.isfinite, values)):
        raise ValueError("Bad wide scores")
    return values


def switch(model, enabled):
    for projection in model.recall_projections:
        projection.enabled = enabled


def score(state, query, ids, docs, judge_scores):
    """Called under the same lock as /judge and /keep. Return only final readings to the caller."""
    profile = state["wide_profile"]
    if not profile:
        raise ValueError("No wide judge")
    if not ids:
        return [], []
    if state["hs"] is not None:
        scores = _checked(state["hs"](query, docs), len(ids))
        if profile == HS:
            return ids, scores
        top = sorted(range(len(ids)), key=lambda i: (-scores[i], ids[i]))[:20]
        ids, docs = [ids[i] for i in top], [docs[i] for i in top]
    model = state["judge"][1]
    try:
        switch(model, False)
        values = _checked(judge_scores(query, docs)["strict"], len(ids))
        return ids, values
    finally:
        switch(model, True)
