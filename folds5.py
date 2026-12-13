from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import sys
def read(p):
    return np.frombuffer(p.read_bytes(),'<f4').reshape(-1,59)
def boundaries(keys):
    return np.r_[0,np.flatnonzero(np.any(keys[1:]!=keys[:-1],axis=1))+1]
def fold(d):
    root=Path(f'cache/orig{d}')
    with ThreadPoolExecutor(5) as pool:
        a=np.concatenate(list(pool.map(read,sorted((root/'rows').glob('*.bin'),key=lambda p:int(p.stem)))))
    meta=a[:,:3].view('i4')
    start=boundaries(meta[:,:2])
    sizes=np.diff(np.r_[start,len(a)])
    truth=np.fromfile(root/'truth.bin','i4').reshape(-1,3)
    targets={}
    for u,i,t in truth:targets.setdefault((u,i),set()).add(t)
    keys=meta[start,:2].copy()
    assert len(keys)==len(targets) and sizes.max()<=100
    y=np.zeros(len(a),dtype=bool)
    rel=[]
    for j,k,(u,i) in zip(start,sizes,keys):
        r=targets[u,i]
        y[j:j+k]=[x in r for x in meta[j:j+k,2]]
        rel.append(len(r))
    print(d,len(start),len(y),sum(rel),y.sum(),sum(y & (a[:,16]>0)),np.mean(np.add.reduceat(y,start)/np.array(rel)),flush=True)
    np.savez(root/'fold.npz',x=a[:,3:],y=y,sizes=sizes,relevant=rel,keys=keys,total=int((root/'total').read_text()))
if __name__=='__main__':
    for d in sys.argv[1:]:fold(int(d))
