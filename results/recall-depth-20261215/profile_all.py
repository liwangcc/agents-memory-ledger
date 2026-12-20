"""Rerun the low-memory experiment on every nonempty J/S query in the frozen inputs."""
from pathlib import Path
import sys
from prefix import sha
import footprint
path=Path(footprint.__file__)
src=path.read_text(encoding='utf8')
orig='    for i in idx[:3]:rerank'
assert src.count(orig)==1
src=src.replace(orig,'    idx=[i for i,q in enumerate(qs) if q["docs"]]\n'+orig)
src=src.replace('f"memory-','f"full-memory-').replace('info=dict(bits=bits,','info=dict(parent=sha(Path(footprint.__file__)),bits=bits,')
exec(compile(src,str(path),'exec'),dict(__name__='__main__',__file__=__file__,footprint=footprint))
