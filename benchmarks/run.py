"""Measure real loopback recall (lexical-only or full semantic + LoRA) on bundled synthetic data, never on a live store."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from agents_memory_ledger import __version__, client, sidecar
from agents_memory_ledger import config as settings


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def _gpu_vram_mib(pids: set[int]) -> float | None:
    tool = shutil.which('nvidia-smi')
    if not tool or not pids:
        return None
    try:
        out = subprocess.run(
            [tool, '--query-compute-apps=pid,used_gpu_memory', '--format=csv,noheader,nounits'],
            timeout=5, capture_output=True, text=True, errors='replace', check=False,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        ).stdout
        total = 0.0
        found = False
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(',')]
            if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) in pids:
                try:
                    total += float(parts[1])
                    found = True
                except ValueError:
                    pass
        if found:
            return round(total, 2)
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _windows_gpu_dedicated_mib(pids: set[int]) -> float | None:
    if os.name != 'nt' or not pids:
        return None
    try:
        script = (
            "$pids = @(" + ",".join(str(p) for p in sorted(pids)) + "); "
            "$c = Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue; "
            "$sum = 0; "
            "foreach ($s in $c.CounterSamples) { "
            "  if ($s.InstanceName -match 'pid_(\\d+)_' -and ($pids -contains [int]$matches[1])) { $sum += $s.CookedValue } "
            "}; "
            "Write-Output ([math]::Round($sum / 1MB, 2))"
        )
        out = subprocess.run(
            ['powershell', '-NoProfile', '-Command', script],
            timeout=8, capture_output=True, text=True, errors='replace', check=False,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        ).stdout.strip()
        val = float(out)
        return round(val, 2) if val > 0 else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def run(data: Path, fixture: dict, repeats: int, *, semantic_python: Path | None = None,
        embedding_model: Path | None = None, reranker_model: Path | None = None,
        reranker_adapter: Path | None = None, reminder_adapter: Path | None = None,
        reranker_profile: str | None = None, reminder_model: Path | None = None) -> dict:
    import psutil

    env = {key: value for key, value in os.environ.items() if not key.upper().startswith('AGENTS_MEMORY_LEDGER_')}
    cfg = settings.load(data, {})
    updates: dict = {'service.port': 'auto', 'recall.semantic_timeout_ms': 3000}
    if semantic_python:
        sidecar_port = _free_port()
        updates.update({
            'models.embedding.mode': 'local',
            'models.embedding.url': f'http://127.0.0.1:{sidecar_port}',
            'models.embedding.model': str(embedding_model.expanduser().resolve()),
            'models.embedding.command': [str(semantic_python.expanduser().resolve()), '-I', '-B', '-u', '{server}'],
        })
        if reranker_model:
            updates.update({
                'models.reranker.enabled': True,
                'models.reranker.model': str(reranker_model.expanduser().resolve()),
            })
        if reranker_adapter:
            updates['models.reranker.adapter'] = str(reranker_adapter.expanduser().resolve())
        if reminder_adapter:
            updates['models.reminder.adapter'] = str(reminder_adapter.expanduser().resolve())
        if reranker_profile:
            updates['models.reranker.profile'] = reranker_profile
        if reminder_model:
            updates['models.reminder.model'] = str(reminder_model.expanduser().resolve())
    (data / 'memory.toml').write_text(settings.changed(cfg, updates), encoding='utf-8')
    started = time.perf_counter()
    with subprocess.Popen([sys.executable, '-m', 'agents_memory_ledger', 'service', 'run', '--data-dir', str(data)],
                          env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as proc:
        try:
            deadline = started + 20
            while not (service := client.find(data)):
                if proc.poll() is not None or time.perf_counter() >= deadline:
                    raise RuntimeError('isolated service failed to start')
                time.sleep(0.025)
            start_ms = round((time.perf_counter() - started) * 1000, 3)
            process = psutil.Process(service['pid'])
            sem_info: dict = {}
            if semantic_python:
                wait_deadline = time.perf_counter() + 180
                while True:
                    _, health = client.call(service, 'GET', '/v1/health', instance='benchmark')
                    sem_info = health.get('semantic', {})
                    if sem_info.get('state') in ('ready', 'indexing'):
                        break
                    if sem_info.get('state') == 'failed' or time.perf_counter() >= wait_deadline:
                        raise RuntimeError(f'semantic sidecar failed to load: {sem_info}')
                    time.sleep(0.5)
            ids = {}
            for fact in fixture['facts']:
                status, out = client.call(service, 'POST', '/v1/tools/call', {
                    'tool': 'fact_store', 'args': {'action': 'add', 'title': fact.get('title') or fact['id'],
                                                  'origin': 'said', 'content': fact['content'],
                                                  'keywords': fact['keywords']}}, instance='benchmark')
                if status != 200 or out['result'].get('status') != 'added':
                    raise RuntimeError(f'failed to seed {fact["id"]}: {status} {out}')
                ids[out['result']['fact_id']] = fact['id']
            if semantic_python:
                loaded_cfg = settings.load(data, {})
                url = sidecar.address(loaded_cfg)
                store_id = sidecar.store_id(loaded_cfg.file(loaded_cfg.values['storage']['database']))
                idx_deadline = time.perf_counter() + 120
                while time.perf_counter() < idx_deadline:
                    if sidecar.lacking(url, store_id, index=True, timeout=30.0) == 0:
                        break
                    time.sleep(0.3)
                _, health = client.call(service, 'GET', '/v1/health', instance='benchmark')
                sem_info = health.get('semantic', {})

            def recall(query, session):
                before = time.perf_counter_ns()
                code, response = client.call(service, 'POST', '/v1/recall', {
                    'prompt': query['text'], 'session_id': session, 'source': fixture.get('source', 'explicit')},
                    instance='benchmark')
                elapsed = round((time.perf_counter_ns() - before) / 1e6, 3)
                if code != 200 or response.get('degraded'):
                    raise RuntimeError(f'recall failed: {query["id"]} ({code}, degraded={response.get("degraded")})')
                shown = [ids[i] for i in response['fact_ids']]
                pointers = [ids[int(i)] for i in re.findall(r'(?m)^#(\d+)=', response['block'])]
                return {'qid': query['id'], 'shown': shown[:5], 'tail': shown[5:], 'pointers': pointers, 'ms': elapsed}

            for query in fixture['queries']:
                recall(query, 'warm-' + query['id'])
            baseline_cpu = sum(process.cpu_times()[:2])
            rss_peak = process.memory_info().rss
            sidecar_rss_peak = 0
            child_pids = {c.pid for c in process.children(recursive=True)}
            for child in process.children(recursive=True):
                try:
                    sidecar_rss_peak = max(sidecar_rss_peak, child.memory_info().rss)
                except psutil.Error:
                    pass
            vram_peak = _gpu_vram_mib(child_pids) or _windows_gpu_dedicated_mib(child_pids) if semantic_python else None
            samples = []
            batch = time.perf_counter()
            for repeat in range(repeats):
                for query in fixture['queries']:
                    samples.append(recall(query, f'{repeat}-{query["id"]}'))
                    rss_peak = max(rss_peak, process.memory_info().rss)
                    for child in process.children(recursive=True):
                        try:
                            sidecar_rss_peak = max(sidecar_rss_peak, child.memory_info().rss)
                        except psutil.Error:
                            pass
            if semantic_python:
                after_vram = _gpu_vram_mib(child_pids) or _windows_gpu_dedicated_mib(child_pids)
                if after_vram is not None:
                    vram_peak = max(vram_peak or 0.0, after_vram)
            wall = time.perf_counter() - batch
            cpu = sum(process.cpu_times()[:2]) - baseline_cpu
            result = {'cold_service_ms': start_ms, 'sampled_peak_service_rss_bytes': rss_peak,
                      'service_cpu_seconds': round(cpu, 4), 'batch_wall_seconds': round(wall, 4), 'rows': samples}
            if semantic_python:
                result['sampled_peak_sidecar_rss_bytes'] = sidecar_rss_peak
                if vram_peak is not None:
                    result['sampled_peak_sidecar_vram_mib'] = vram_peak
                result['semantic'] = {
                    'device': sem_info.get('device'),
                    'judge_loaded': bool(sem_info.get('judge_loaded')),
                    'reminder_loaded': bool(sem_info.get('reminder_loaded')),
                    'judge_profile': sem_info.get('judge_profile'),
                }
            return result
        finally:
            try:
                client.stop(data, wait=5)
            finally:
                if proc.poll() is None:
                    proc.terminate()


def summarize(rows: list, fixture: dict, repeats: int) -> dict:
    """Keep the published first-pass accuracy and all-pass timing metrics for older receipts."""
    targets = {q['id']: set(q['targets']) for q in fixture['queries']}
    if not targets or repeats < 1 or len(targets) != len(fixture['queries']) or len(rows) != repeats * len(targets):
        raise ValueError('incomplete fixture or receipt')
    first = rows[:len(targets)]
    qids = list(targets)
    for offset in range(0, len(rows), len(targets)):
        if [r['qid'] for r in rows[offset:offset + len(targets)]] != qids:
            raise ValueError('query order does not match the fixture')
    positives = [r for r in first if targets[r['qid']]]
    negatives = [r for r in first if not targets[r['qid']]]
    times = sorted(r['ms'] for r in rows)
    return {'hits_at_5': sum(bool(targets[r['qid']].intersection(r['shown'])) for r in positives),
            'positive_queries': len(positives), 'negative_queries': len(negatives),
            'negative_queries_with_output': sum(bool(r['shown']) for r in negatives),
            'non_target_facts_at_5': sum(len(set(r['shown']) - targets[r['qid']]) for r in first),
            'query_count': len(times), 'warm_p50_ms': round(statistics.median(times), 3),
            'warm_p95_ms': times[math.ceil(len(times) * 0.95) - 1]}


def verified(path: Path, sha: str, fixture: dict) -> dict:
    receipt = json.loads(path.read_bytes())
    if (receipt['fixture_sha256'] != sha
            or receipt['summary'] != summarize(receipt['rows'], fixture, receipt['repeats'])):
        raise ValueError(f'{path}: receipt or fixture mismatch')
    return receipt


def regressions(baseline: dict, candidate: dict, fixture: dict) -> list[str]:
    """Compare every repetition of two verified receipts, including each target of a multi-fact query."""
    for field in ('fixture_sha256', 'device', 'semantic', 'repeats'):
        if baseline.get(field) != candidate.get(field):
            raise ValueError(f'incomparable receipts: {field} differs')
    targets = {q['id']: set(q['targets']) for q in fixture['queries']}
    known = {f['id'] for f in fixture['facts']}
    problems = []
    for i, (old, new) in enumerate(zip(baseline['rows'], candidate['rows'], strict=True)):
        qid = old['qid']
        label = f'round {i // len(targets) + 1}, {qid}'
        want = targets[qid]
        for row in (old, new):
            ids = row['shown'] + row.get('tail', []) + row.get('pointers', [])
            if (len(row['shown']) > 5 or (row.get('tail') and len(row['shown']) != 5)
                    or len(ids) != len(set(ids)) or not (set(ids) | want) <= known):
                raise ValueError(f'{label}: invalid fact IDs in receipt or fixture')
        if any(field in old and field not in new for field in ('tail', 'pointers')):
            raise ValueError(f'{label}: candidate lacks baseline detail')
        # Historical receipts only recorded the first five full facts.
        before = old['shown'] + old.get('tail', [])
        after = new['shown'] + (new['tail'] if 'tail' in old else [])
        worse = [fid for rank, fid in enumerate(before) if fid in want and fid not in after[:rank + 1]]
        noise = sorted(set(after) - set(before) - want)
        if worse:
            problems.append(f'{label}: lost or lower-ranked targets {worse}')
        if noise:
            problems.append(f'{label}: new non-target facts {noise}')
        if 'pointers' in old:
            previous, current = set(old['pointers']), set(new['pointers'])
            lost = sorted((previous & want) - current - set(after))
            added = sorted(current - previous - want - set(before))
            if lost:
                problems.append(f'{label}: lost target pointers {lost}')
            if added:
                problems.append(f'{label}: new non-target pointers {added}')
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', type=Path, default=Path(__file__).with_name('synthetic.json'))
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--verify', type=Path, help='recalculate metrics from a saved JSON receipt')
    parser.add_argument('--baseline', type=Path, help='fail on any target regression or new noise in any round')
    parser.add_argument('--semantic-python', type=Path, help='optional model Python to measure semantic/LoRA recall')
    parser.add_argument('--embedding-model', type=Path, help='bge-m3 model directory (with --semantic-python)')
    parser.add_argument('--reranker-model', type=Path, help='Qwen3-Reranker-0.6B directory (optional)')
    parser.add_argument('--reranker-adapter', type=Path, help='recall-lora adapter.safetensors (optional)')
    parser.add_argument('--reminder-adapter', type=Path, help='keep-lora directory (optional)')
    args = parser.parse_args()
    if not 1 <= args.repeats <= 100:
        parser.error('--repeats must be between 1 and 100')
    if args.semantic_python and not args.embedding_model:
        parser.error('--embedding-model is required with --semantic-python')
    raw = args.fixture.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    fixture = json.loads(raw)
    try:
        baseline = verified(args.baseline, sha, fixture) if args.baseline else None
        report = verified(args.verify, sha, fixture) if args.verify else measure(args, fixture, sha)
        problems = regressions(baseline, report, fixture) if baseline else []
    except (KeyError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report['summary'] if args.verify else report, indent=2))
    if problems:
        raise SystemExit('\n'.join(problems))


def measure(args, fixture: dict, sha: str) -> dict:
    with tempfile.TemporaryDirectory(prefix='ledger-bench-') as tmp:
        report = run(Path(tmp), fixture, args.repeats, semantic_python=args.semantic_python,
                     embedding_model=args.embedding_model, reranker_model=args.reranker_model,
                     reranker_adapter=args.reranker_adapter, reminder_adapter=args.reminder_adapter)
    mode = 'cpu-lexical (no models)'
    if args.semantic_python:
        dev = report.get('semantic', {}).get('device') or 'unknown'
        parts = ['bge-m3']
        if args.reranker_model:
            parts.append('qwen3-reranker-0.6b')
        if args.reranker_adapter:
            parts.append('recall-lora')
        if args.reminder_adapter:
            parts.append('keep-lora')
        mode = f'{dev} ({" + ".join(parts)})'
    report.update(ledger=__version__, device=mode, platform=platform.system(),
                  python=platform.python_version(), fixture=args.fixture.name, fixture_sha256=sha,
                  repeats=args.repeats, summary=summarize(report['rows'], fixture, args.repeats))
    return report


if __name__ == '__main__':
    main()
