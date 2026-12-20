"""Storage-station format probes: is a time written into a fact changed, cut or dropped on the way in and out?

    python probes.py <temp dir>

Writes probes-result.json. A probe that is refused with a message is not a defect; one that is changed silently is."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import shutil
import sys
import tempfile
import time

import harness as h
import scoring

PAD = 'filler '


def padded(probe):
    """A probe whose text is filled to an exact length, the date staying at the very end."""
    if 'fill' not in probe:
        return probe['content']
    room = probe['fill'] - len(probe['content'].replace('{pad}', ''))
    pad = (PAD * (room // len(PAD) + 1))[:room]
    text = probe['content'].replace('{pad}', pad)
    assert len(' '.join(text.split())) == probe['fill'], (probe['id'], len(text))
    return text


def main(temp_dir):
    probes = h.read(h.HERE / 'probes.json')
    out = h.HERE / 'probes-result.json'
    assert not out.exists()
    data = Path(tempfile.mkdtemp(prefix='tf-probes-', dir=temp_dir))
    today = datetime.now(timezone.utc).date()
    rows = []
    try:
        with h.service(data, 'M0') as (srv, cfg, _):
            ids = {}
            for n, probe in enumerate(probes['tool']):
                text = padded(probe)
                answer = h.tool(srv, action='add', title=f'probe {probe["id"]}', origin='said', content=text, keywords=[])
                row = dict(id=probe['id'], what=probe['what'], chars=len(text),
                           status=answer.get('status') or answer.get('refused'),
                           message=(answer.get('message') or '')[:160])
                if answer.get('status') == 'added':
                    ids[probe['id']] = fact_id = answer['fact_id']
                    kept = h.stored(cfg, fact_id)['content']
                    read = (h.tool(srv, action='get', fact_ids=[fact_id]).get('facts') or [{}])[0].get('content') or ''
                    row.update(stored_same=kept == text, stored_same_but_outer_space=kept == text.strip(),
                               get_same=read == kept, marks_in_store=scoring.kept(kept, probe['marks']))
                rows.append(row)
            h.wait_index(cfg)
            for probe, row in zip(probes['tool'], rows):
                if probe['id'] not in ids:
                    continue
                r = h.recall(srv, probe['ask'], 'explicit', 'probe-' + probe['id'])
                body = dict((int(i), line) for i, line in h.BODY.findall(r['block']))
                listed = dict((int(i), line) for i, line in h.POINTER.findall(r['block']))
                fact_id = ids[probe['id']]
                line = body.get(fact_id) or listed.get(fact_id)
                row.update(recalled='body' if fact_id in body else 'pointer' if fact_id in listed else 'absent',
                           marks_in_line=scoring.kept(line, probe['marks']) if line else None,
                           line_cut=line.endswith('…') if line else None,
                           by_title=line == f'probe {probe["id"]}' if line else None)
            for probe in probes['since']:
                since = probe['since']
                if since.startswith('+'):
                    since = (today + timedelta(days=int(since))).isoformat()
                before = set(h.rejected(data))
                h.new_file(data, probe['id'] + '.md', f'probe {probe["id"]}', probe['content'], since)
                h.tool(srv, action='stats')
                got = h.rows(cfg, "SELECT f.fact_id, v.valid_from FROM facts f JOIN fact_versions v ON v.fact_id = "
                                  "f.fact_id AND v.status = 'current' WHERE f.content = ?", (probe['content'],))
                refused = bool(set(h.rejected(data)) - before)
                outcome = 'kept' if got and got[0]['valid_from'] == since else \
                    'changed' if got else 'refused' if refused else 'dropped'
                rows.append(dict(id=probe['id'], what=probe['what'], since_written=probe['since'], outcome=outcome,
                                 expected=probe['expect'], valid_from=got[0]['valid_from'] if got else None))
            # the first person's turn is told once about every file that was not taken
            told = h.recall(srv, 'Which shift services the weighbridge printer?', 'person', 'probe-told')['block']
            notices = told.count('was not saved as a fact')
    finally:
        time.sleep(2)
        shutil.rmtree(data, ignore_errors=True)
    h.write(out, dict(utc_today=today.isoformat(), local_today=datetime.now().date().isoformat(), rows=rows,
                      refusal_notices=notices))
    for row in rows:
        print(row)
    print('refusal notices told to the next person turn:', notices)


if __name__ == '__main__':
    main(sys.argv[1])
