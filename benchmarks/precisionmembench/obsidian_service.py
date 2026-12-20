"""Obsidian MOC baseline for PrecisionMemBench: benchmarks/run_obsidian.py's vault and Hermes-driven reading behind
ledger_service.py's /add, /search, /reset and /wait contract.

    python benchmarks/precisionmembench/obsidian_service.py

One vault per user_id, rebuilt on each /add (notes, the index.md MOC, the CLAUDE.md rules) with ledger_service's
title and, when LEDGER_PMB_KEYWORDS is set, the same agent-written keywords as the notes' tags. /search asks the
Hermes agent the query with the standing rules and MOC, as run_obsidian.run_one does: the results are the notes it read
or its search_files output named, in that order. Environment: LEDGER_PMB_ROOT (where the vaults go), LEDGER_PMB_PORT
(default 8090), LEDGER_PMB_KEYWORDS, OBS_HERMES (default hermes), OBS_MODEL (default deepseek-v4.1-flash-1017, the
model of the earlier Obsidian baseline), OBS_LOG (JSONL, per search: notes, tool calls, tokens, time). Run from the
repository root with PYTHONPATH=src;benchmarks;benchmarks/precisionmembench."""
import json
import os
import re
import shutil
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import ledger_service
from run_obsidian import build_vault, run_one

HERMES = os.environ.get("OBS_HERMES", "hermes")
MODEL = os.environ.get("OBS_MODEL", "deepseek-v4.1-flash-1017")
LOG = Path(os.environ.get("OBS_LOG") or ledger_service.ROOT.with_suffix(".jsonl"))


class Vaults:
    def __init__(self):
        self.lock = threading.Lock()
        self.facts: dict[str, dict[str, dict]] = {}  # user -> note id -> fact
        self.prompts: dict[str, str] = {}  # user -> standing rules and MOC

    def reset(self):
        with self.lock:
            shutil.rmtree(ledger_service.ROOT, ignore_errors=True)
            ledger_service.ROOT.mkdir(parents=True)
            self.facts.clear()
            self.prompts.clear()

    def add(self, user: str, text: str, belief: str):
        assert re.fullmatch(r"[a-z0-9-]+", belief), belief  # run_obsidian reads notes back from their file names
        with self.lock:
            facts = self.facts.setdefault(user, {})
            facts[belief] = {"id": belief, "title": ledger_service.title_of(text), "content": text,
                             "keywords": ledger_service.KEYWORDS[belief] if ledger_service.KEYWORDS else []}
            vault = ledger_service.ROOT / user
            shutil.rmtree(vault, ignore_errors=True)
            self.prompts[user] = build_vault(vault, {"facts": list(facts.values())})[0]

    def wait(self):
        pass

    def search(self, user: str, query: str, limit: int) -> list[dict]:
        with self.lock:
            if user not in self.facts:
                return []
            prompt, known = self.prompts[user], set(self.facts[user])
        row = run_one(HERMES, ledger_service.ROOT / user, prompt, {"id": "q", "text": query}, known, model=MODEL)
        with self.lock, LOG.open("a", encoding="utf-8") as log:
            log.write(json.dumps({k: row[k] for k in ("shown", "tool_calls", "turn_ms", "wall_ms", "tokens", "model")})
                      + "\n")
        return [{"id": b, "memory": "", "metadata": {"beliefId": b}} for b in row["shown"][:limit]]


if __name__ == "__main__":
    ledger_service.STORES = Vaults()  # the Handler reads this module global
    port = int(os.environ.get("LEDGER_PMB_PORT", "8090"))
    ThreadingHTTPServer.allow_reuse_address = False  # on Windows reuse lets a stale wrapper share the port silently
    with ThreadingHTTPServer(("127.0.0.1", port), ledger_service.Handler) as server:
        print(f"obsidian PrecisionMemBench wrapper ({MODEL}) on {port}", flush=True)
        server.serve_forever()
