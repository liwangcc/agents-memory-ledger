"""Registered learning-rate control. Runs against the original B2 input and environment checks."""
from pathlib import Path
from contextlib import redirect_stdout,redirect_stderr
import sys
here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path.insert(0,str(root/'training'))
from derive import derive
assert derive()==(here/'control.py').read_bytes()
from scenario_4060 import local_recipe,flow,LOCK
from scenario_keywords import load,save,require
from v4_data import file_sha,check_base
import control
import train

baseline=root/'training/runs/judge-q3r-0.6b-20261214-b2-4060-1'
run=here/'half-4060'
reg=here/'half-lock.json'
assert reg==control.LOCK
def plan():
    prev=load(baseline/'manifest.json')
    assert file_sha(baseline/'manifest.json')=='d28a2020a1bf7d114147f81f9c925910e6c065d9378976b9384dd411e8478413'
    assert file_sha(LOCK)==prev['lock_sha256']=='0743acc9b83b43604656afaa6dafd29cd1430b02f90b1932a7e2de93ccaaae53'
    lock=flow.verify_lock()
    assert lock['scorer']==flow.s.environment() and lock['inputs']==prev['data']
    check_base(flow.s.BASE)
    assert train.prompt_hashes('v4')==prev['prompt_sha256']
    assert prev['hyperparameters']['lr']==train.RATE==.0002
    h=prev['hyperparameters']|dict(lr=.0001)
    assert h['total_steps']==5490 and h['micro_batch']==16
    return lock,dict(parent=file_sha(LOCK),reference=file_sha(baseline/'manifest.json'),
        hyperparameters=h,versions=lock['trainer_versions'],device=lock['trainer_device'],
        inputs=lock['inputs'],policy=lock['policy'],live_j=lock['live_j'],live_s=lock['live_s'],
        files={n:file_sha(here/n) for n in ('half.py','run.sh','derive.py','control.py')},
        seed=0,scope='Only development data. Use existing B2 filters, selection and tie breaks. No release.')
def main():
    op=sys.argv[1]
    with local_recipe():
        lock,expected=plan()
        if op=='register':
            assert not run.exists()
            save(reg,expected)
            print('registered',file_sha(reg),expected['device'],expected['hyperparameters'],flush=True)
            return
        assert load(reg)==expected and file_sha(reg)==sys.argv[2]
        if op=='fit':
            train.set_seed(0)
            checked=flow.fit.checked(flow.s.BASE,lock)
            run.mkdir(exist_ok=False)
            print('verified inputs and schedules',checked[2]['counts'],flush=True)
            with (run/'train.log').open('x',encoding='utf8') as f,redirect_stdout(f),redirect_stderr(f):
                control.train_fresh(flow.s.BASE,run,lock,*checked)
        elif op=='score':
            control.select(run)
        else:raise ValueError(op)
if __name__=='__main__':main()
