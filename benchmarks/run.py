"""Measure real loopback lexical recall on the bundled synthetic data, never on a live store."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time

import psutil

from agents_memory_ledger import __version__, client


def run(data: Path, fixture: dict, repeats: int) -> dict:
    env = {key: value for key, value in os.environ.items() if not key.upper().startswith('AGENTS_MEMORY_LEDGER_')}
    (data / 'memory.toml').write_text('[service]\nport = "auto"\n', encoding='utf-8')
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
            ids = {}
            for fact in fixture['facts']:
                status, out = client.call(service, 'POST', '/v1/tools/call', {
                    'tool': 'fact_store', 'args': {'action': 'add', 'origin': 'said', 'content': fact['content'],
                                                  'keywords': fact['keywords']}}, instance='benchmark')
                if status != 200 or out['result']['status'] != 'added':
                    raise RuntimeError(f'failed to seed {fact["id"]}')
                ids[out['result']['fact_id']] = fact['id']

            def recall(query, session):
                before = time.perf_counter_ns()
                code, response = client.call(service, 'POST', '/v1/recall', {
                    'prompt': query['text'], 'session_id': session, 'source': 'explicit'}, instance='benchmark')
                elapsed = round((time.perf_counter_ns() - before) / 1e6, 3)
                if code != 200 or response.get('degraded'):
                    raise RuntimeError(f'recall failed: {query["id"]} ({code})')
                return [ids[i] for i in response['fact_ids'][:5]], elapsed

            for query in fixture['queries']:
                recall(query, 'warm-' + query['id'])
            baseline_cpu = sum(process.cpu_times()[:2])
            rss_peak = process.memory_info().rss
            samples = []
            batch = time.perf_counter()
            for repeat in range(repeats):
                for query in fixture['queries']:
                    seen, elapsed = recall(query, f'{repeat}-{query["id"]}')
                    samples.append({'qid': query['id'], 'shown': seen, 'ms': elapsed})
                    rss_peak = max(rss_peak, process.memory_info().rss)
            wall = time.perf_counter() - batch
            cpu = sum(process.cpu_times()[:2]) - baseline_cpu
            return {'cold_service_ms': start_ms, 'sampled_peak_service_rss_bytes': rss_peak,
                    'service_cpu_seconds': round(cpu, 4), 'batch_wall_seconds': round(wall, 4), 'rows': samples}
        finally:
            try:
                client.stop(data, wait=5)
            finally:
                if proc.poll() is None:
                    proc.terminate()


def summarize(rows: list, fixture: dict, repeats: int) -> dict:
    targets = {q['id']: set(q['targets']) for q in fixture['queries']}
    if repeats < 1 or len(targets) != len(fixture['queries']) or len(rows) != repeats * len(targets):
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--verify', type=Path, help='recalculate metrics from a saved JSON receipt')
    args = parser.parse_args()
    if not 1 <= args.repeats <= 100:
        parser.error('--repeats must be between 1 and 100')
    raw = Path(__file__).with_name('synthetic.json').read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    fixture = json.loads(raw)
    if args.verify:
        recorded = json.loads(args.verify.read_text(encoding='utf-8'))
        summary = summarize(recorded['rows'], fixture, recorded['repeats'])
        if recorded['fixture_sha256'] != sha or recorded['summary'] != summary:
            raise SystemExit('receipt or fixture mismatch')
        print(json.dumps(summary, indent=2))
        return
    with tempfile.TemporaryDirectory(prefix='ledger-bench-') as tmp:
        report = run(Path(tmp), fixture, args.repeats)
    report.update(ledger=__version__, device='cpu-lexical (no models)', platform=platform.system(),
                  python=platform.python_version(), fixture_sha256=sha, repeats=args.repeats,
                  summary=summarize(report['rows'], fixture, args.repeats))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
