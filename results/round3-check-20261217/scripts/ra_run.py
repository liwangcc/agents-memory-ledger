"""R-A1 explicit-only, with or without the facts' keywords: run_acceptance.main on a derived copy of the set.

    python ra_run.py <mode> <R-A1.json> <kw|nokw> <models dir> <out dir>

nokw empties every fact's keywords (the word stream then reads only titles and content), standing in for keywords
written in words the user never says. The derived copy goes to <out dir> and is deleted after the run."""
import json
import sys
from pathlib import Path

import run_acceptance

run_acceptance.SOURCES = ('explicit',)  # person matched explicit on all 240 questions in R-A1


def main(mode, set_path, variant, models, out_dir):
    assert variant in ('kw', 'nokw')
    data = json.loads(Path(set_path).read_text(encoding='utf-8'))
    if variant == 'nokw':
        for ws in data['workspaces']:
            for f in ws['facts']:
                f['keywords'] = []
    out = Path(out_dir) / variant
    out.mkdir(parents=True, exist_ok=True)
    copy = out / f'set-{mode}.tmp'
    copy.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
    try:
        run_acceptance.main(mode, copy, models, out)
    finally:
        copy.unlink()


if __name__ == '__main__':
    main(*sys.argv[1:6])
