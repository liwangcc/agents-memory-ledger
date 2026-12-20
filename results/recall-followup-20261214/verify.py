"""Verify the archived work and re-create CPU reports in a temporary directory."""
from pathlib import Path
import subprocess, tempfile, sys, json, hashlib
here=Path(__file__).resolve().parent
root=here.parents[1]
manifest=here/"sha256.json"
def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def inventory():
    return {p.relative_to(here).as_posix():sha(p) for p in sorted(here.rglob("*")) if p.is_file()
            and p!=manifest and "__pycache__" not in p.parts and p.suffix!=".pyc"}
def main():
    if not __debug__:raise RuntimeError("Assertions required")
    if sys.argv[1]=="seal":
        with manifest.open("xb") as f:f.write((json.dumps(inventory(),indent=2)+"\n").encode())
        print("sealed",sha(manifest))
        return
    if sys.argv[1]=="dates":
        from date_report import main as dates
        from single import main as single
        from confirm_report import main as confirm
        from day_report import main as days
        dataset=sys.argv[2]
        out=Path(sys.argv[3])
        for fn in (dates,single,confirm,days):fn(dataset,out)
        return
    assert sys.argv[1]=="check"
    inventory0=inventory()
    assert inventory0==json.loads(manifest.read_bytes()),"file integrity failed"
    assert inventory0["small/full.json"]=="6ef1c8a19f2d8584d8d0dc6f7f47820a30b9215fcf9c4422c701069f8049a711"
    assert inventory0["small/pilot/fit.json"]=="8e5145942c97102e529209a0d55c92293126a10444aca320ee1b347f70adafe3"
    package=json.loads((here/"package.json").read_bytes())
    for k,digest in package["files"].items():
        if k.startswith("models/"):assert sha(root/k)==digest
    from half_report import main as half
    with tempfile.TemporaryDirectory() as folder:
        temp=Path(folder)
        from midpoint_report import main as midpoint
        from noise import main as noise
        half(temp)
        midpoint(temp)
        noise(temp)
        subprocess.run([sys.argv[2],"-B",str(Path(__file__).resolve()),"dates",sys.argv[3],folder],cwd=root,check=True)
        assert len(list(temp.iterdir()))==14
        for f in temp.iterdir():assert sha(f)==inventory0[f.name],f.name
    assert inventory()==inventory0
    print("verified",len(inventory0),"files and 14 re-created outputs",sha(manifest))
if __name__=="__main__":
    main()
