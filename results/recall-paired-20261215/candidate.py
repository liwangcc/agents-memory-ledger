"""Receipt checks for experiment-local process registration. Never edits the shipped registry."""
from pathlib import Path
import hashlib
import json
import os
import sys

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / 'src/agents_memory_ledger/engine/semantic'
ASSETS = Path(os.environ['LOCALAPPDATA']) / 'ledger-eval'
BASE = {'08': ASSETS/'instinct-0.8b-ca19763', '2b': ASSETS/'instinct-2b-37e8252'}


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def checked(name):
    dest = HERE/name
    lock = read(dest/'lock.json')
    reg = read(dest/'e2.json')
    adapter = dest/'e2.safetensors'
    assert lock['name'] == name and lock['script'] == sha(HERE/'train24.py')
    assert lock['plan'] == sha(HERE/'plan.json') and lock['layers'] == 24
    assert lock['train'] == read(HERE/'plan.json')['train']
    assert reg['lock'] == sha(dest/'lock.json') and reg['sha256'] == sha(adapter)
    assert (reg['epoch'], reg['steps'], reg['n']) == (2, 1830, 29265)
    return adapter


def register(name):
    adapter = checked(name)
    sys.path.insert(0, str(SRC))
    import instinct
    # All changes are local to the benchmark process. Retain the exact base checks.
    if name == '08':
        small = {
            'config.json': 'b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204',
            'model.safetensors.index.json': '0bb711c853492ea29891c458adfd11448ab287bc84f45a6ecaa728cbf407659a',
            'model.safetensors-00001-of-00001.safetensors':
                '3ea8b474c562e9786835eb63e442401f5d5ebe28ad173c656c07703a88438bf2'
        }
        assert set(small) <= instinct._FILES.keys()
        instinct._FILES.update(small)
    weights = 'model.safetensors-00001-of-00001.safetensors'
    assert read(HERE/name/'lock.json')['weight'] == instinct._FILES[weights]
    instinct._ADAPTERS = {sha(adapter): 24}
    return instinct, adapter


if __name__ == '__main__':
    import runpy
    name, server = sys.argv[1:]
    assert name in BASE and Path(server).resolve() == SRC.parents[1]/'sidecar_server.py'
    assert Path(os.environ['SEMANTIC_JUDGE_MODEL']).resolve() == BASE[name]
    expected = {'2b': 'instinct-2b-int8', '08': 'instinct-2b-bf16'}
    assert os.environ['SEMANTIC_JUDGE_PROFILE'] == expected[name]
    instinct, adapter = register(name)
    assert Path(os.environ['SEMANTIC_JUDGE_ADAPTER']).resolve() == adapter
    sys.argv = [server]
    runpy.run_path(server, run_name='__main__')
