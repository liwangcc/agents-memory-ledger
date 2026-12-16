"""R-A1 through the real service: one temp store per workspace and source, one Ledger mode per call.

    python run_acceptance.py <mode> <R-A1.json> <models dir> <out dir>

<mode> is a key of benchmarks/locomo_local.JUDGES; the 2B modes read the base from AML_BENCH_INSTINCT. <models dir>
holds bge-m3 and Qwen3-Reranker-0.6B. Writes <out dir>/<mode>.json: fact ids, order and timing only, no sentence.
Run from the repository root with PYTHONPATH=src:benchmarks (src;benchmarks on Windows)."""
from pathlib import Path
import hashlib
import json
import sys
import tempfile
import time

from locomo_local import JUDGES, judge
from run import run

SOURCES = ('explicit', 'person')


def main(mode, set_path, models, out_dir):
    assert mode in JUDGES, mode
    raw = Path(set_path).read_bytes()
    workspaces = json.loads(raw)['workspaces']
    out = Path(out_dir) / f'{mode}.json'
    assert not out.exists(), 'a mode runs once: results are not overwritten or spliced'
    out.parent.mkdir(parents=True, exist_ok=True)
    setup = judge(mode, Path(models))
    record = dict(mode=mode, set_sha256=hashlib.sha256(raw).hexdigest(), profile=setup['reranker_profile'],
                  started=time.strftime('%Y-%m-%dT%H:%M:%S%z'), runs=[])
    for ws in workspaces:
        facts = [dict(id=f['id'], title=f['title'], keywords=f['keywords'], content=f['content']) for f in ws['facts']]
        for source in SOURCES:
            fixture = dict(facts=facts, queries=[dict(id=q['id'], text=q['text']) for q in ws['queries']],
                           source=source)
            with tempfile.TemporaryDirectory(prefix='ra1-') as tmp:
                receipt = run(Path(tmp), fixture, 1, semantic_python=Path(sys.executable),
                              embedding_model=Path(models) / 'bge-m3', **setup)
            sem = receipt['semantic']
            assert sem['judge_loaded'] and sem['judge_profile'] == setup['reranker_profile'], sem
            record['runs'].append(dict(workspace=ws['workspace'], source=source, semantic=sem,
                                       vram_mib=receipt.get('sampled_peak_sidecar_vram_mib'),
                                       rows=[{k: r[k] for k in ('qid', 'shown', 'tail', 'pointers', 'ms')}
                                             for r in receipt['rows']]))
            print(ws['workspace'], source, 'done', flush=True)
    record['finished'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    out.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding='utf8')
    print('written', out)


if __name__ == '__main__':
    main(*sys.argv[1:5])
