"""Install only hash-checked wheels in a private, disposable env. Never mutate the training venv."""
from pathlib import Path
import hashlib,sys,venv,zipfile
here=Path(__file__).resolve().parent
prefix=Path(sys.prefix)
env=prefix.parent/'dates-lr1'
pkgs=env/'lib/python3.12/site-packages'
versions=(here/'agents_memory_ledger/engine/semantic/local-runtime.txt').read_text()
wheels=list((here/'wheels').glob('*.whl'))
assert len(wheels)==8
for path in wheels:
    assert 'sha256:'+hashlib.sha256(path.read_bytes()).hexdigest() in versions
if not env.exists():
    venv.EnvBuilder(with_pip=False,symlinks=False).create(env)
    (pkgs/'base-packages.pth').write_text(str(prefix/'lib/python3.12/site-packages')+'\n')
for path in wheels:
    with zipfile.ZipFile(path) as z:z.extractall(pkgs)
assert (env/'bin/python').exists()
print('ready',env)
