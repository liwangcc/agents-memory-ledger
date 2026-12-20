"""Exploratory grouped cross-validation across both development sets with a noise ceiling on each."""
from calibrate import J,S,grid,base,fold,apply,Counter,here,arms,matrix,np,hashlib,json,x

def s_fold(r):
    return int(hashlib.sha256(r["key"].split("/")[0].encode()).hexdigest(),16)%5
def choose(j,s,jmask,smask,matj,mats):
    index=matj[jmask].sum(0)
    aux=mats[smask].sum(0)
    js=[r for r,c in zip(J,jmask) if c]
    ss=[r for r,c in zip(S,smask) if c]
    wl=25*len(js)//258
    zl=10*sum(not r['targets'] for r in js)//123
    # Use the unmodified model for S reference. Do not trade away existing S quality for J.
    budget=min(72*len(ss)//88,aux[0][1])
    candidates=[i for i,(_,w,z,_,_) in enumerate(index) if w<=wl and z<=zl and aux[i,1]<=budget]
    def key(i):
        h,w,z,m,e=index[i]
        sh,sw,sz,sm,se=aux[i]
        return h+sh,e+se+m+sm,-w-sw,-z-sz,-i
    winner=max(candidates,key=key)
    for rows,d,arr in ((js,j,index),(ss,s,aux)):
        rec=apply(rows,d,grid[winner])
        assert tuple(rec[k] for k in 'HWZME')==tuple(arr[winner])
    return grid[winner]

def run(arm):
    j,s=arm['jdev'],arm['sdev']
    matj,mats=matrix(J,j),matrix(S,s)
    fj,fs=np.array(list(map(fold,J))),np.array(list(map(s_fold,S)))
    a,b=Counter(),Counter()
    fitted=[]
    for f in range(5):
        cfg=choose(j,s,fj!=f,fs!=f,matj,mats)
        a.update(apply([r for r in J if fold(r)==f],j,cfg))
        b.update(apply([r for r in S if s_fold(r)==f],s,cfg))
        fitted.append(cfg)
    cfg=choose(j,s,fj>=0,fs>=0,matj,mats)
    return dict(j_cv=a,s_cv=b,folds=fitted,fit=cfg,j_fit=apply(J,j,cfg),s_fit=apply(S,s,cfg))
def main():
    out={}
    for tag,arm in arms():
        if 'zero' in tag:continue
        rec=out[tag]=run(arm)
        print(tag,*[','.join(str(rec[k][v]) for v in 'HWZME') for k in ['j_cv','s_cv','j_fit','s_fit']],rec['fit'])
    (here/'joint.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf8')
if __name__=='__main__':main()
