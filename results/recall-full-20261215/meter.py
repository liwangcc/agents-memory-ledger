"""Run the sidecar entry point with the local Transformers overlay. Record CUDA allocator high-water marks."""
import json,os,sys,runpy,time,threading
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import torch
target=Path(os.environ['SEMANTIC_DB']).parent/'allocator.json'
def monitor():
    tmp=target.with_suffix('.part')
    while True:
        time.sleep(.25)
        if not torch.cuda.is_initialized():continue
        d=dict(allocated=torch.cuda.max_memory_allocated()/2**20,reserved=torch.cuda.max_memory_reserved()/2**20)
        tmp.write_text(json.dumps(d))
        tmp.replace(target)
threading.Thread(target=monitor,daemon=True).start()
runpy.run_path(sys.argv[2],run_name='__main__')
