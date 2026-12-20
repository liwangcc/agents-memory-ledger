"""Fetch immutable 3080 receipts by SFTP. Never publish an incomplete or altered checkpoint."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from candidate import HERE, sha, read, checked

REMOTE = 'D:/ledger-paired-1215'
DEST = HERE/'2b'
TAGS = ['e0h', 'e1', 'e1h', 'e2', 'e2h', 'e3']


def remote_hashes():
    paths = [f'/mnt/d/ledger-paired-1215/2b/{tag}.safetensors' for tag in TAGS]
    cmd = ['ssh','-T','-oBatchMode=yes','-oConnectTimeout=20','my-pc',
           'wsl.exe','-d','Ubuntu-24.04','--','sha256sum',*paths]
    output = subprocess.check_output(cmd,timeout=150).decode('ascii').splitlines()
    result = {}
    for path, line in zip(paths, output, strict=True):
        digest, actual = line.split()
        assert path == actual and len(digest)==64
        result[Path(path).name] = digest
    return result


def collect(mode):
    DEST.mkdir(exist_ok=True)
    complete = mode == 'all'
    tags = TAGS[:TAGS.index(mode)+1] if mode in TAGS else {'probe': [], 'primary': ['e2'], 'all': TAGS}[mode]
    files = ['lock.json']
    for tag in tags:
        files += [tag+'.json',tag+'.safetensors']
        if complete:
            files.append('val-16-'+tag+'.json')
    if complete:
        files.append('external-16.json')
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        tmp = Path(tmp)
        items = [f for f in files if not (DEST/f).exists()]
        commands = ['cd '+REMOTE, 'get run-2b.log']
        commands += ['get 2b/'+f for f in items]
        print('fetching', mode, items, flush=True)
        subprocess.run(['sftp', '-oBatchMode=yes', '-oConnectTimeout=15', '-oServerAliveInterval=25',
                        '-b', '-', 'my-pc'], input='\n'.join(commands)+'\n', cwd=tmp,
                       text=True, check=True, timeout=7200)
        def path(f):
            return (tmp if f in items else DEST)/f
        lock = read(path('lock.json'))
        assert lock['name']=='2b' and lock['script']==sha(HERE/'train24.py')
        assert lock['plan']==sha(HERE/'plan.json') and lock['train']==read(HERE/'plan.json')['train']
        assert lock['weight']==read(HERE.parent/'recall-full-20261215/2b/lock.json')['weight']
        assert len(lock['probe_norms'])==72 and all(n>0 for n in lock['probe_norms'])
        if complete:
            hashes = remote_hashes()
        for tag in tags:
            r = read(path(tag+'.json'))
            assert r['lock']==sha(path('lock.json'))
            assert r['sha256']==sha(path(tag+'.safetensors'))
            if complete:
                assert r['sha256']==hashes[tag+'.safetensors']
                v = read(path('val-16-'+tag+'.json'))
                assert v['adapter']==r['sha256'] and v['script']==sha(HERE/'evaluate.py')
                assert v['epoch']==r['epoch'] and v['batches']==513
        if complete:
            assert read(path('external-16.json'))['adapter']==read(path('e2.json'))['sha256']
            assert 'complete 2b' in (tmp/'run-2b.log').read_text(encoding='utf8')
            with (tmp/'remote-sha256.json').open('x') as out:
                json.dump(hashes,out,indent=2)
            (tmp/'remote-sha256.json').replace(DEST/'remote-sha256.json')
        for f in items:
            (tmp/f).rename(DEST/f)
        (tmp/'run-2b.log').replace(HERE/'run-2b.log')
    if 'e2' in tags:
        checked('2b')
    print('verified', mode, lock['gpu'], lock['parameters'], lock['lr'], flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['probe','primary','all', *TAGS])
    collect(parser.parse_args().mode)
