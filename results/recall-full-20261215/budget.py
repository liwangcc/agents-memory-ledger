"""Post-hoc paired noise budget, unchanged candidate eligibility. Never used to select an epoch."""
from report import read,here,prior,c,joint,Counter,json
import numpy as np

def score(values):
    arm=c.decode(values)
    j,s=arm['jdev'],arm['sdev']
    fj=np.array([c.fold(r) for r in c.J])
    fs=np.array([joint.s_fold(r) for r in c.S])
    matj,mats=c.matrix(c.J,j),c.matrix(c.S,s)
    def choose(jmask,smask):
        a=matj[jmask].sum(0)
        b=mats[smask].sum(0)
        empty=sum(not r['targets'] for r,use in zip(c.J,jmask) if use)
        valid=np.where((a[:,1]*258<=13*sum(jmask)) & (a[:,2]*123<=3*empty) & (b[:,1]*88<=25*sum(smask)))[0]
        def key(i):
            h,w,z,m,e=a[i]
            sh,sw,sz,sm,se=b[i]
            return (h+sh,m+sm,e+se,-w-sw,-z-sz,-abs(c.grid[i][2]-c.base[2]),-i)
        return c.grid[max(valid,key=key)]
    def trial(f):
        t=choose(fj!=f,fs!=f)
        return dict(cfg=t,j=c.apply([r for r,i in zip(c.J,fj) if f<0 or i==f],j,t),
                     s=c.apply([r for r,i in zip(c.S,fs) if f<0 or i==f],s,t))
    folds=[trial(i) for i in range(5)]
    return dict(folds=folds,fit=trial(-1),j=sum((Counter(r['j']) for r in folds),Counter()),
                s=sum((Counter(r['s']) for r in folds),Counter()))
def main():
    out={}
    for path in sorted(here.glob('windows-*.json'))+sorted((here/'2b').glob('val-*.json')):
        row=read(path)
        rec=out[path.stem]=score(row['scores'])
        print(path.stem,*['/'.join(str(item[k]) for k in 'HWZME') for item in (rec['j'],rec['s'],rec['fit']['j'],rec['fit']['s'])],rec['fit']['cfg'])
    (here/'budget.json').write_text(json.dumps(out,indent=2),encoding='utf8')
if __name__=='__main__':main()
