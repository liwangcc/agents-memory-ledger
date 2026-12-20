"""Offline CPU integrity checks for all three runs, both validation paths and derived results."""
from pathlib import Path
import json,hashlib,math,contextlib,io,sys
from safetensors import safe_open
import calibrate,compare,check_profiles,joint
here=Path(__file__).resolve().parent
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def manifest():
    return {p.relative_to(here).as_posix():sha(p) for p in sorted(here.rglob('*')) if p.is_file()
            and p.suffix in ('.py','.sh','.ps1','.json','.csv','.safetensors') and p.name!='sha256.json'}
def main():
    spec=read(here/'plan.json')
    assert sha(here/'calibrate.py')==spec['calibration_script']
    assert sha(here/'fit.py')==spec['fitting_script']
    results=read(here/'calibration.json')
    for key,size in [('06',786432),('08',884736),('2b',1572864)]:
        folder=here/key
        reg=read(folder/'lock.json')
        assert [reg[k] for k in ('epochs','batch','lr','seed','layers','parameters','rank','alpha')]==[3,16,.0001,0,4,size,16,16]
        assert reg['script']==spec['fitting_script'] and reg['prefix']['source']==sha(here/'prefix.py')
        assert reg['cache_check']['n']==80 and reg['cache_check']['max']<.5
        offset=24 if key=='06' else 20
        expected={f'model.layers.{n}.mlp.{p}_proj.lora_{letter}.weight' for n in range(offset,offset+4)
                  for p in ['gate','up','down'] for letter in 'AB'}
        for e in range(1,4):
            epoch=read(folder/f'e{e}.json')
            assert epoch['lock']==sha(folder/'lock.json')
            path=folder/f'e{e}.safetensors'
            assert epoch['sha256']==sha(path) and epoch['n']==29265 and epoch["steps"]==1830 and math.isfinite(epoch['loss'])
            with safe_open(str(path),framework='numpy') as f:
                assert set(f.keys())==set(reg['modules'])==expected
                assert sum(math.prod(f.get_slice(k).get_shape()) for k in f.keys())==size
        for bits in ((16,8) if key=='2b' else (16,)):
            val=read(folder/f'val-{bits}.json')
            assert len(val['scores'])==4 and val['batches']==513 and len(val['direct_check'])==5
            assert all(len(v)==5739 and all(map(math.isfinite,v)) for v in val['scores'])
            ext=read(folder/f'external-{bits}.json')
            assert ext['bits']==bits and ext['epoch']==2 and len(ext['rows'])==398
            for e in range(1,4):
                assert results[f'{key}-4L-{bits}-e{e}']['loss']>calibrate.x.lock['policy']['old_loss_max']
    assert read(here/'profiles.json')['full-memory-3080-8-4.json']['comparison']['n']==2807
    assert len(read(here/'rank.json'))==5
    before=manifest()
    if (here/'sha256.json').exists():assert read(here/'sha256.json')==before
    for module in (calibrate,joint,compare,check_profiles):
        with contextlib.redirect_stdout(io.StringIO()):module.main()
        print('replayed',module.__name__)
    assert manifest()==before
    if '--seal' in sys.argv:
        with (here/'sha256.json').open('x',encoding='utf8') as f:json.dump(before,f,indent=2)
    print('verified',len(before),'files')
if __name__=='__main__':main()
