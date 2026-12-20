"""Isolated service for the time-fidelity runs: a temp data dir, an auto port, a clean environment, and the calls
the stations make (write a fact, read it back, score a pair, recall). Never touches the daily service."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import os
import re
import socket
import sqlite3
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
HOME = HERE.parents[1]
SRC = HOME / 'src'
VENDOR = HOME.parent / 'hermes-optimization/vendor/models'
SMALL = VENDOR / 'qwen3-reranker-0.6b'
INSTINCT = Path(os.environ.get('LOCALAPPDATA', '')) / 'ledger-eval/instinct-2b-37e8252'
sys.path.insert(0, str(SRC))
from agents_memory_ledger import client, config, sidecar  # noqa: E402

# group -> (reranker base, recall adapter, profile)
GROUPS = {
    'M0': (SMALL, HOME / 'models/recall-lora/adapter.safetensors', 'standard'),
    'M1': (INSTINCT, HOME / 'models/instinct-2b/adapter-24l-e2.safetensors', 'instinct-2b-int8'),
    'M2': (INSTINCT, HOME / 'models/instinct-2b/adapter-24l-e2.safetensors', 'instinct-2b-bf16'),
    'M3': (INSTINCT, HOME / 'models/instinct-2b/adapter.safetensors', 'instinct-2b-int8'),
}
POINTER = re.compile(r'(?m)^#(\d+)=(.*)$')
BODY = re.compile(r'(?m)^- #(\d+) \[[^\]]*\] (.*)$')


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=1, allow_nan=False), encoding='utf8')


@contextmanager
def service(data, group, engine=None):
    """The real service process on *data* with *group*'s reranker; the reminder is off (it is not part of recall)."""
    base, adapter, profile = GROUPS[group]
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    cfg = config.load(data, {})
    opts = {'service.port': 'auto', 'recall.semantic_timeout_ms': 3000, 'models.embedding.mode': 'local',
            'models.embedding.url': f'http://127.0.0.1:{port}', 'models.embedding.model': str(VENDOR / 'bge-m3'),
            'models.embedding.command': [sys.executable, '-I', '-B', '-u', '{server}'],
            'models.reranker.enabled': True, 'models.reranker.model': str(base), 'models.reranker.profile': profile,
            'models.reranker.adapter': str(adapter), 'models.reminder.enabled': False, 'lifecycle.idle_seconds': 900,
            **{'engine.' + k: v for k, v in (engine or {}).items()}}
    (data / 'memory.toml').write_text(config.changed(cfg, opts), encoding='utf8')
    cfg = config.load(data, {})
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(('AGENTS_MEMORY_LEDGER_', 'SEMANTIC_'))}
    env.update(SEMANTIC_DEVICE='cuda', PYTHONPATH=str(SRC), OMP_NUM_THREADS='4')
    with subprocess.Popen([sys.executable, '-B', '-u', '-m', 'agents_memory_ledger', 'service', 'run', '--data-dir',
                           str(data)], env=env, cwd=str(HOME), stdout=subprocess.DEVNULL) as p:
        try:
            start = time.monotonic()
            while not (srv := client.find(data)):
                assert time.monotonic() - start < 45 and p.poll() is None, 'service start'
                time.sleep(.1)

            def health():
                return client.call(srv, 'GET', '/v1/health', instance='benchmark')[1]['semantic']
            while (h := health())['state'] not in ('ready', 'indexing'):
                assert h['state'] != 'failed' and time.monotonic() - start < 300, (h['state'], h.get('reason'))
                time.sleep(.4)
            assert h['device'] == 'cuda' and h['judge_loaded'], h
            assert h.get('judge_profile') == profile, h
            yield srv, cfg, dict(load_s=round(time.monotonic() - start, 2), health=h)
        except BaseException:
            if (data / sidecar.OUTPUT).is_file():
                print((data / sidecar.OUTPUT).read_text(errors='replace')[-1500:], flush=True)
            raise
        finally:
            try:
                client.stop(data, wait=5)
            finally:
                if p.poll() is None:
                    p.terminate()


def call(srv, url, payload):
    status, res = client.call(srv, 'POST', '/v1/' + url, payload, instance='benchmark', timeout=40.)
    assert status == 200, (status, url, str(res)[:190])
    return res


def tool(srv, **args):
    """One fact_store call as an agent makes it: the engine's answer, or {'refused': code, 'message'} when the
    service turns the call down."""
    status, res = client.call(srv, 'POST', '/v1/tools/call', {'tool': 'fact_store', 'args': args},
                              instance='benchmark', timeout=40.)
    if status == 200:
        return res['result']
    assert status in (400, 409, 422) and res.get('code'), (status, str(res)[:190])
    return {'refused': res['code'], 'message': res.get('message', '')}


def add(srv, fact):
    return tool(srv, action='add', title=fact['title'], origin='said', content=fact['content'], keywords=[])


def database(cfg):
    return cfg.file(cfg.values['storage']['database'])


def rows(cfg, sql, args=()):
    """Read the temp store directly, read-only."""
    with sqlite3.connect(f'file:{database(cfg).as_posix()}?mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        return [dict(r) for r in db.execute(sql, args)]


def stored(cfg, fact_id):
    """(content, valid_from, recorded_on, tags) of a current fact as the store holds it, or None."""
    got = rows(cfg, "SELECT f.content, f.tags, v.valid_from, v.recorded_on FROM facts f LEFT JOIN fact_versions v "
                    "ON v.fact_id = f.fact_id AND v.status = 'current' WHERE f.fact_id = ?", (fact_id,))
    return got[0] if got else None


def wait_index(cfg, seconds=600):
    url, store = sidecar.address(cfg), sidecar.store_id(database(cfg))
    stop = time.monotonic() + seconds
    while sidecar.lacking(url, store, index=True, timeout=30.) != 0:
        assert time.monotonic() < stop, 'index timeout'
        time.sleep(.3)


def judge(cfg, query, ids):
    """The strict logits of *ids* for *query*, through the service's own scoring path, all in one batch."""
    status, r = sidecar.send(sidecar.address(cfg), sidecar.store_id(database(cfg)), '/judge',
                             dict(query=query, ids=ids, k=0, scores_only=True), timeout=30.)
    assert status == 200 and [f['fact_id'] for f in r['facts']] == ids, (status, r)
    return [f['strict'] for f in r['facts']]


def recall(srv, text, source, sid):
    start = time.perf_counter()
    r = call(srv, 'recall', dict(prompt=text, session_id=sid, source=source))
    return dict(ms=round((time.perf_counter() - start) * 1e3, 1), degraded=bool(r['degraded']),
                reason=r.get('degraded_reason') or '', judge=r['stages'].get('judge'), shown=list(r['fact_ids']),
                ptr=[int(i) for i, _ in POINTER.findall(r['block'])], block=r['block'])


def new_file(data, name, title, body, since=''):
    """A fact written the way the product takes a start date: a new file in facts/ with a since line."""
    head = ['---', f'title: {title}', 'origin: said', *([f'since: {since}'] if since else []), '---', body, '']
    (Path(data) / 'facts' / name).write_text('\n'.join(head), encoding='utf8', newline='\n')


def edit_file(data, fact_id, body, since=''):
    """Change a fact through its file: a new text, and with *since* the day it started to hold."""
    path = Path(data) / 'facts' / f'{fact_id}.md'
    lines = path.read_text(encoding='utf8').split('\n')
    end = next(n for n in range(1, len(lines)) if lines[n].strip() == '---')
    head = [line for line in lines[:end] if not line.startswith('since:')] + ([f'since: {since}'] if since else [])
    path.write_text('\n'.join([*head, '---', body, '']), encoding='utf8', newline='\n')


def rejected(data):
    return sorted(p.name for p in (Path(data) / 'facts/rejected').glob('*.md'))
