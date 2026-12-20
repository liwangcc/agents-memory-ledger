"""Bundle only tracked runtime inputs, candidate runtime code and synthetic fixtures."""
import subprocess,zipfile
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parents[1]
files=set(subprocess.check_output(['git','ls-files','src/agents_memory_ledger','models/keep-lora','models/recall-lora'],cwd=root).decode().splitlines())
files.add('src/agents_memory_ledger/engine/semantic/instinct.py')
with zipfile.ZipFile(here/'service.zip','w',zipfile.ZIP_DEFLATED) as z:
    for rel in sorted(files):
        z.write(root/rel,rel)
    z.write(here/'service.py','service.py')
    z.write(here.parent/'midpoint-validation-20261214/fixtures.json','fixtures.json')
