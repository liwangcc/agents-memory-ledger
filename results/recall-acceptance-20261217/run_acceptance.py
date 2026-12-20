"""R-A2 through the real service (PLAN.md section 4): one temp store per workspace, explicit source only.

    python run_acceptance.py <mode> <R-A2.json> <models dir> <out dir> [<keys dir>]

<mode> is a key of benchmarks/locomo_local.JUDGES; the 2B modes read the base from AML_BENCH_INSTINCT. <models dir>
holds bge-m3 and Qwen3-Reranker-0.6B. With <keys dir> (a folder of keys-old-Wn.json from the old-guidance saver),
every fact's title and keywords come from there instead: the arm that measures the keyword guidance change. Writes
<out dir>/<mode>.json: fact ids, order and timing only, no sentence. Run from the repository root with
PYTHONPATH=src;benchmarks."""
from pathlib import Path
import hashlib
import json
import sys
import tempfile
import time

from locomo_local import JUDGES, judge
from run import run


def main(mode, set_path, models, out_dir, keys_dir=None):
    assert mode in JUDGES, mode
    raw = Path(set_path).read_bytes()
    workspaces = json.loads(raw)['workspaces']
    out = Path(out_dir) / f'{mode}.json'
    assert not out.exists(), 'a mode runs once: results are not overwritten or spliced'
    out.parent.mkdir(parents=True, exist_ok=True)
    setup = judge(mode, Path(models))
    record = dict(mode=mode, set_sha256=hashlib.sha256(raw).hexdigest(), profile=setup['reranker_profile'],
                  keys=None, started=time.strftime('%Y-%m-%dT%H:%M:%S%z'), runs=[])
    for ws in workspaces:
        facts = [dict(id=f['id'], title=f['title'], keywords=f['keywords'], content=f['content']) for f in ws['facts']]
        if keys_dir:
            path = Path(keys_dir) / f"keys-old-{ws['workspace']}.json"
            keys = json.loads(path.read_text(encoding='utf8'))
            record['keys'] = 'old guidance'
            record.setdefault('keys_sha256', {})[ws['workspace']] = hashlib.sha256(path.read_bytes()).hexdigest()
            facts = [dict(f, title=keys[f['id']]['title'], keywords=keys[f['id']]['keywords']) for f in facts]
        fixture = dict(facts=facts, queries=[dict(id=q['id'], text=q['text']) for q in ws['queries']],
                       source='explicit')
        with tempfile.TemporaryDirectory(prefix='ra2-') as tmp:
            receipt = run(Path(tmp), fixture, 1, semantic_python=Path(sys.executable),
                          embedding_model=Path(models) / 'bge-m3', **setup)
        sem = receipt['semantic']
        assert sem['judge_loaded'] and sem['judge_profile'] == setup['reranker_profile'], sem
        record['runs'].append(dict(workspace=ws['workspace'], source='explicit', semantic=sem,
                                   vram_mib=receipt.get('sampled_peak_sidecar_vram_mib'),
                                   rows=[{k: r[k] for k in ('qid', 'shown', 'tail', 'pointers', 'ms')}
                                         for r in receipt['rows']]))
        print(ws['workspace'], 'done', flush=True)
    record['finished'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    out.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding='utf8')
    print('written', out)


if __name__ == '__main__':
    main(*sys.argv[1:6])
