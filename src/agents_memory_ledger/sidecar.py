"""The semantic sidecar the service runs for its own store, when memory.toml names the command for it
([models.embedding] command): started when the service starts, stopped when it stops. The sidecar is told this
process is its client, so it also leaves on its own, models and all, if the service is killed."""
from __future__ import annotations

import hashlib
import http.client
import json
import logging
import os
import re
import subprocess
import time
import urllib.parse
from pathlib import Path

from . import lifecycle
from .config import DEFAULT_SIDECAR_URL, RECALL_LIMIT_MS, Config

LOG = logging.getLogger("agents_memory_ledger.sidecar")
SERVER = Path(__file__).with_name("sidecar_server.py")  # the sidecar this package ships: "{server}" in a command
DEFAULT_URL = DEFAULT_SIDECAR_URL  # where the engine looks for a sidecar when no address is set
OUTPUT = lifecycle.LOG.with_name("sidecar.log")
JUDGE_FLOOR_MS = 1500  # the engine gives its judge at least this long, whatever recall.semantic_timeout_ms says
INSTINCT_4B = "instinct-4b-int4"  # the profile in which hs picks and the 4B decides (engine/semantic/chosen.py)
INSTINCT_4B_FLOOR_MS = 5000  # and what that gets
PROBE_SECONDS = 10.0  # how long timed() waits: a lookup this slow fits no wait recall is allowed
INCOMPATIBLE = ("it answers /health for this store but closes the connection after the answer, so no lookup, "
                f"reranking or index request is sent to it; start it with {SERVER}, which is what {{server}} in "
                "[models.embedding] command stands for")


def address(config: Config) -> str:
    url = config.values["models"]["embedding"]["url"]
    return (DEFAULT_URL if url == "auto" else url).rstrip("/")


def store_id(database: Path) -> str:
    """How a sidecar names the store it indexes: the engine's own rule."""
    return hashlib.sha256(os.path.normcase(str(Path(database).resolve())).encode("utf-8")).hexdigest()


def judge_floor(config: Config) -> int:
    """How long the engine waits for the reranker of *config* at the least, in milliseconds."""
    reranker = config.values["models"]["reranker"]
    return INSTINCT_4B_FLOOR_MS if reranker["enabled"] and reranker["profile"] == INSTINCT_4B else JUDGE_FLOOR_MS


def health(url: str, timeout: float = 2.0) -> dict | None:
    """What the sidecar at *url* says about itself, and whether it keeps the connection open after saying it
    (keeps_connection: requests for work go only over a connection it kept). None when nothing answers. Asked
    directly: loopback never goes through a proxy."""
    parts = urllib.parse.urlsplit(url)
    connection = http.client.HTTPConnection(parts.hostname, parts.port, timeout=timeout)
    try:
        connection.request("GET", "/health")
        response = connection.getresponse()
        answer = json.loads(response.read())
        return {**answer, "keeps_connection": not response.will_close} if isinstance(answer, dict) else None
    except (OSError, ValueError, http.client.HTTPException):
        return None
    finally:
        connection.close()


def state(config: Config, process: subprocess.Popen | None = None) -> dict:
    """Where the semantic side of this store stands; *process* is the sidecar this service started, if any.
        off       semantic recall is not configured
        starting  the service's sidecar has not answered yet: it loads its models before it serves
        ready     a sidecar for this store answers
        indexing  as ready, but its judge reads an index that still lacks some facts
        failed    the service's sidecar has exited, or it answers that its model did not load
        incompatible  it answers for this store but closes the connection after its health answer:
                  no request for work is sent to it
        absent    nothing answers at the address and this service runs no sidecar
        foreign   what answers indexes another store, or does not say which: recall does not use it
    With it comes store_id, the name a sidecar must give for this store; with an answer also the device, the facts
    indexed and held, and whether a judge model is loaded."""
    if config.values["models"]["embedding"]["mode"] != "local":
        return {"state": "off"}
    ours = {"store_id": store_id(config.file(config.values["storage"]["database"]))}
    answer = health(address(config), timeout=0.5)
    if answer is None:
        if process is None:
            return {"state": "absent", **ours}
        if process.poll() is None:
            return {"state": "starting", **ours}
        return {"state": "failed", "detail": f"the sidecar exited with code {process.returncode}", **ours}
    device = answer.get("device")
    seen = {**ours, "device": device if device in ("cpu", "cuda", "mps") else None,
            "facts_indexed": answer.get("facts_indexed") if type(answer.get("facts_indexed")) is int else None,
            "facts": answer.get("facts") if type(answer.get("facts")) is int else None, "judge_loaded": bool(answer.get("judge"))}
    if answer.get("judge_profile") in ("instinct-2b-bf16", "instinct-2b-int8", INSTINCT_4B):
        seen["judge_profile"] = answer["judge_profile"]
    if answer.get("wide_profile") in ("hs-rerank-1", "instinct-2b-bf16", "instinct-2b-int8"):
        seen["wide_profile"] = answer["wide_profile"]
        seen["wide_prefilter"] = "hs-rerank-1" if answer.get("wide_prefilter") == "hs-rerank-1" else None
    if answer.get("store_id") != ours["store_id"]:
        return {"state": "foreign", **seen}
    if answer.get("ok") is not True:
        return {"state": "failed", "detail": "the sidecar reported that its model did not load", **seen}
    if not answer.get("keeps_connection"):
        return {"state": "incompatible", "detail": INCOMPATIBLE, **seen}
    counted = isinstance(seen["facts_indexed"], int) and isinstance(seen["facts"], int)
    # without a judge every lookup indexes what is new before it answers; the judge reads the index as it is
    behind = seen["judge_loaded"] and counted and seen["facts_indexed"] < seen["facts"]
    return {"state": "indexing" if behind else "ready", **seen}


class Foreign(ConnectionRefusedError):
    """A request for work was not sent: what is at the address did not, just now and on this connection, say that
    it is this store's sidecar, ready, and keeping the connection. *why*: "unanswered" (nothing said in time which
    store it indexes: busy, or gone), "foreign" (another store's, or it does not say), "unready" (its model is not
    loaded), "incompatible" (it closed the connection after its answer)."""

    def __init__(self, why: str, url: str):
        super().__init__(f"the sidecar of this store does not answer at {url} ({why})")
        self.why = why


def _open(url: str, store: str, check: float, headers: dict) -> tuple[http.client.HTTPConnection, dict]:
    """A connection to the sidecar at *url* on which it has just said that it is ready and indexes *store*, and
    which it keeps open: what is sent over it next reaches the process that said so. Asking on one connection and
    sending on another would leave a moment in which the address can go to another store's sidecar. And what it said."""
    parts = urllib.parse.urlsplit(url)
    connection = http.client.HTTPConnection(parts.hostname, parts.port, timeout=check)
    try:
        connection.connect()
        connection.auto_open = 0  # never a second connection: it could reach whoever holds the address by then
        connection.request("GET", "/health", headers=headers)
        response = connection.getresponse()
        seen = json.loads(response.read())
    except (OSError, ValueError, http.client.HTTPException):
        connection.close()
        raise Foreign("unanswered", url) from None
    why = ("foreign" if response.status != 200 or not isinstance(seen, dict) or seen.get("store_id") != store else
           "unready" if seen.get("ok") is not True else "incompatible" if response.will_close else "")
    if why:
        connection.close()
        raise Foreign(why, url)
    return connection, seen


class Line:
    """One recall's requests over one connection, for one thread: connecting and asking who answers takes as long as a
    small request itself, and a recall makes three or four. Every request but these goes by send()."""

    def __init__(self):
        self._held = None

    def health(self, url: str, store: str, timeout: float, headers: dict) -> dict | None:
        """What this store's sidecar says about itself, when it is ready; else None."""
        self.close()
        try:
            self._held, seen = _open(url, store, timeout, headers)
        except Foreign:
            return None
        return seen

    def send(self, url: str, store: str, route: str, body: dict, timeout: float, *, check: float = 1.0,
             headers: dict | None = None) -> tuple[int, object]:
        """As send(), leaving the connection open for the next request. One found closed is opened anew, which asks
        again who answers: the sidecar only reads for a request, or indexes what it has not yet, so it may come twice."""
        held, self._held = self._held, None
        if held is not None:
            try:
                return self._over(held, route, body, timeout, headers)
            except ConnectionError:
                pass
        return self._over(_open(url, store, check, headers or {})[0], route, body, timeout, headers)

    def _over(self, connection, route: str, body: dict, timeout: float, headers: dict | None) -> tuple[int, object]:
        try:
            connection.sock.settimeout(timeout)
            connection.request("POST", route, json.dumps(body).encode("utf-8"),
                               {"Content-Type": "application/json", **(headers or {})})
            response = connection.getresponse()
            data = response.read()
            if not response.will_close:
                self._held, connection = connection, None
            return response.status, json.loads(data) if data else None
        finally:
            if connection is not None:
                connection.close()

    def close(self) -> None:
        if self._held is not None:
            self._held.close()
            self._held = None


def send(url: str, store: str, route: str, body: dict, timeout: float, *, check: float = 1.0,
         headers: dict | None = None) -> tuple[int, object]:
    """One request for work to the sidecar of *store*: (HTTP status, its JSON answer). Raises Foreign when what
    answers at *url* is not that sidecar (nothing is sent then), OSError or http.client.HTTPException when the
    request, once sent, gets no answer within *timeout*."""
    connection, _ = _open(url, store, check, headers or {})
    try:
        connection.sock.settimeout(timeout)
        connection.request("POST", route, json.dumps(body).encode("utf-8"),
                           {"Content-Type": "application/json", "Connection": "close", **(headers or {})})
        response = connection.getresponse()
        data = response.read()
        return response.status, json.loads(data) if data else None
    finally:
        connection.close()


def timed(url: str, store: str, route: str, body: dict, timeout: float | None = None) -> tuple[float | None, str]:
    """(milliseconds the sidecar of *store* took to answer one request, ""), or (None, why it was not timed): one
    of Foreign's reasons (nothing was sent), "dropped" (the connection broke before an answer came), "error" (it
    answered with an error), or "silent": the request was sent and the whole of *timeout* (PROBE_SECONDS) passed
    without an answer. Only that last one says the sidecar is slow."""
    try:
        connection, _ = _open(url, store, 1.0, {})
    except Foreign as refused:
        return None, refused.why
    started = time.perf_counter()
    sent = False
    try:
        connection.sock.settimeout(timeout or PROBE_SECONDS)
        connection.request("POST", route, json.dumps(body).encode("utf-8"),
                           {"Content-Type": "application/json", "Connection": "close"})
        sent = True
        response = connection.getresponse()
        if response.status != 200:
            return None, "error"
        response.read()
        return (time.perf_counter() - started) * 1000, ""
    except TimeoutError:
        return None, "silent" if sent else "dropped"
    except (OSError, http.client.HTTPException):
        return None, "dropped"
    finally:
        connection.close()


def lacking(url: str, store: str, index: bool = False, timeout: float | None = None) -> int | None:
    """The facts the sidecar of *store* at *url* has no current vector for; with *index*, after it indexed what
    it could within *timeout* (it goes on by itself after that). While it builds its index it does not answer
    this: then what its health counts lack, if they lack any. None: not known (it did not say, or it is not that
    sidecar and nothing was sent). 0 is the only answer that means the index is whole."""
    try:
        status, answer = send(url, store, "/sync", {} if index else {"limit": 0}, timeout or PROBE_SECONDS)
        return int(answer["remaining"]) if status == 200 else None
    except Foreign:
        return None
    except (OSError, ValueError, TypeError, KeyError, http.client.HTTPException):
        seen = health(url, timeout=1.0) or {}
        indexed, facts = seen.get("facts_indexed"), seen.get("facts")
        behind = seen.get("store_id") == store and isinstance(indexed, int) and isinstance(facts, int) and indexed < facts
        return facts - indexed if behind else None


def budget_for(took: float | None) -> int | None:
    """The recall.semantic_timeout_ms that leaves room for a lookup that took *took* ms: half as much again, in
    whole hundreds. None when that is more than recall may wait at all."""
    if took is None:
        return None
    wanted = int(-(-took * 1.5 // 100) * 100)
    return wanted if wanted <= RECALL_LIMIT_MS else None


def start(config: Config) -> subprocess.Popen | None:
    """Run the configured sidecar for this store. None when semantic recall is off, no command is configured, or
    a sidecar already answers at the address (someone else runs it: it is left alone, and recall uses it only
    when it indexes this store)."""
    embedding, reranker = config.values["models"]["embedding"], config.values["models"]["reranker"]
    if embedding["mode"] != "local" or not embedding["command"]:
        return None
    url = address(config)
    database = config.file(config.values["storage"]["database"])
    there = health(url, timeout=1.0)
    if there is not None:
        if there.get("store_id") == store_id(database):
            LOG.info("a sidecar for this store already answers at %s: not starting another", url)
        else:
            LOG.warning("the sidecar at %s indexes another store: not used, recall stays lexical", url)
        return None
    environ = {**os.environ, "SEMANTIC_DB": str(database), "SEMANTIC_STORE_ID": store_id(database),
               "SEMANTIC_PORT": url.rsplit(":", 1)[1], "SEMANTIC_MODEL": str(config.file(embedding["model"])),
               "SEMANTIC_CACHE": str(config.data_dir / "sidecar-cache"), "SEMANTIC_CLIENT_PID": str(os.getpid()),
               "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    # what /health calls the embedder, for what was measured with one alone: by its directory, or the one above a
    # snapshot's in Hugging Face's cache ("models--BAAI--bge-m3/snapshots/5617a9f6")
    model = config.file(embedding["model"])
    name = model.parent.parent.name if model.parent.name == "snapshots" else model.name
    environ["SEMANTIC_MODEL_ID"] = "bge-m3" if re.search(r"(?<![^\W_])bge-m3$", name, re.I) else name
    # Never inherit another store's choice of model, precision or adapters.
    for key in ("JUDGE_MODEL", "JUDGE_ADAPTER", "JUDGE_PROFILE", "WIDE_HS"):
        environ.pop("SEMANTIC_" + key, None)
    if reranker["wide_hs"] and (config.values["recall"]["explicit_wide"] or reranker["profile"] == INSTINCT_4B):
        environ["SEMANTIC_WIDE_HS"] = str(config.file(reranker["wide_hs"]))
    if reranker["enabled"] and reranker["model"]:
        environ["SEMANTIC_JUDGE_MODEL"] = str(config.file(reranker["model"]))
        environ["SEMANTIC_JUDGE_PROFILE"] = reranker["profile"]
        if reranker["adapter"]:
            environ["SEMANTIC_JUDGE_ADAPTER"] = str(config.file(reranker["adapter"]))
    command = [str(SERVER) if part == "{server}" else part for part in embedding["command"]]
    output = config.data_dir / OUTPUT
    output.parent.mkdir(parents=True, exist_ok=True)
    environ["SEMANTIC_LOG"] = str(output)
    try:
        # Dependencies may print inputs and credentials to either stream. The bundled sidecar writes its
        # reviewed diagnostics directly to SEMANTIC_LOG, including safe locations for startup failures.
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   env=environ, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except OSError as exc:  # recall stays lexical; the doctor says the sidecar does not answer
        LOG.error("the sidecar could not be started (%s)", lifecycle.failed(exc))
        return None
    LOG.info("sidecar started pid=%d address=%s", process.pid, url)
    return process


def stop(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(10)
    except subprocess.TimeoutExpired:
        process.kill()
    LOG.info("sidecar stopped")
