"""Pilot pairs through the local Hindsight environment's own sentence-transformers, against this run's scores.

Run with %TEMP%/aml-cross12/hind/Scripts/python.exe. Offline, pilot only. The model is built with the arguments of
hindsight_api 1.3.2 LocalSTCrossEncoder.initialize and scored in its batches of 32. Importing hindsight_api itself
fails in that environment today (pydantic against typing_inspection), so its class is not instantiated.
"""
from importlib.metadata import version
import os

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

import torch  # noqa: E402
from sentence_transformers import CrossEncoder  # noqa: E402

from common import HS, OUT, load, require, rows, save  # noqa: E402

model = CrossEncoder(str(HS), device=None, model_kwargs={"low_cpu_mem_usage": False}, trust_remote_code=False,
                     activation_fn=torch.nn.Identity())
mine = load(OUT / "scores/pilot/hs.json")["scores"]
worst = pairs = 0
for suite, batch in rows("pilot").items():
    for r in batch:
        theirs = model.predict([(r["q"], d) for _, d in r["docs"]], batch_size=32, show_progress_bar=False).tolist()
        require(len(theirs) == len(mine[suite][r["qid"]]), "length mismatch")
        worst = max(worst, *(abs(x - y) for x, y in zip(theirs, mine[suite][r["qid"]])))
        pairs += len(theirs)
save(OUT / "hs-parity.json", dict(
    pairs=pairs, max_abs_diff=worst, passed=worst <= 0.01, device=str(next(model.model.parameters()).device),
    versions={p: version(p) for p in ("sentence-transformers", "transformers", "torch", "hindsight-api-slim")}))
print("HS PARITY", pairs, "pairs, max abs diff", round(worst, 6), load(OUT / "hs-parity.json")["versions"])
