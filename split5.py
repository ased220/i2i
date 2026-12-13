"""Fixed-candidate comparison for the archived solution."""
import sys
import time
from pathlib import Path
import numpy as np
import lightgbm as lgb

archive=Path('archive/6800ce7c')
names=lgb.Booster(model_file=str(archive/'ranker.txt')).feature_name()
seen_idx=names.index('seen')
def load(days):
    parts=[]
    for day in days:
        with np.load(f'cache/orig{day}/fold.npz') as z:
            parts.append({k:z[k] for k in ('x','y','sizes','relevant','keys')})
    return {k:np.concatenate([z[k] for z in parts]) for k in parts[0]}

def fit(a,objective,segment=None):
    x,y,n=a['x'],a['y'],a['sizes']
    if segment is not None:
        mask=x[:,seen_idx]==segment
        count=np.add.reduceat(mask,np.cumsum(n)-n)
        n=count[count>0]
        x,y=x[mask],y[mask]
    assert n.sum()==len(x)
    params=dict(objective=objective,num_leaves=23,min_data_in_leaf=120,
        learning_rate=.065,lambda_l2=2.,max_bin=127,deterministic=True,force_col_wise=True,
        num_threads=5,seed=417,verbosity=-1)
    if objective=='lambdarank':
        params.update(lambdarank_truncation_level=13,label_gain=[0,1])
    if objective=='rank_xendcg':
        params.update(objective_seed=417)
    print('fit',objective,segment,len(x),sum(y.tolist()),time.ctime(),flush=True)
    data=lgb.Dataset(x,label=y.astype(np.int32),group=n,feature_name=names)
    return lgb.train(params,data,num_boost_round=110)

def predict(m,x):
    return m.predict(x,num_threads=5,raw_score=True)
def paired(models,x):
    out=np.empty(len(x))
    for segment,m in enumerate(models):
        mask=x[:,seen_idx]==segment
        if mask.any():out[mask]=predict(m,x[mask])
    return out

def rerank_slots(n,x,base,special):
    # Assign the original ranks of each segment to its newly ordered items.
    q=np.repeat(np.arange(len(n)),n)*2+x[:,seen_idx].astype(int)
    source=np.lexsort((-base,q))
    dest=np.lexsort((-special,q))
    scores=np.empty(len(base))
    # Unique order also handles ties between segments.
    order=np.lexsort((-base,q//2))
    positions=np.empty(len(base))
    positions[order]=-np.arange(len(base))
    scores[dest]=positions[source]
    return scores

def compare(day,days):
    a=load(days)
    v=load([day])
    x,y,n,rel=v['x'],v['y'],v['sizes'],v['relevant']
    first=np.cumsum(n)-n
    q=np.repeat(np.arange(len(n)),n)
    discount=1/np.log2(2+np.arange(10))
    weight=np.r_[discount,np.zeros(90)][np.arange(len(y))-first[q]]
    ideal=discount.cumsum()[np.minimum(rel,10)-1]
    groups,inv=np.unique(v['keys'][:,0],return_inverse=True)
    counts=np.bincount(inv)
    ref=None
    def report(name,s):
        nonlocal ref
        order=np.lexsort((-s,q))
        dcg=weight*y[order]
        ndcg=np.add.reduceat(dcg,first)/ideal
        familiar=np.add.reduceat(dcg*x[order,seen_idx],first)/ideal
        if ref is None:ref=ndcg
        diffs=np.bincount(inv,weights=ndcg-ref)
        boot=[]
        rng=np.random.default_rng(42)
        for i in range(1500):
            j=rng.integers(len(groups),size=len(groups))
            boot.append(diffs[j].sum()/counts[j].sum())
        print('eval',day,name,'ndcg',round(ndcg.mean(),7),'known',round(familiar.mean(),7),
              'new',round((ndcg-familiar).mean(),7),'top_seen',round(x[order[first],seen_idx].mean(),5),
              'CI',np.quantile(boot,[.025,.975]),flush=True)
    print('fold',day,len(n),'targets',sum(rel),'recall',np.mean(np.add.reduceat(y,first)/rel))
    def score(kind,seg=None):
        path=Path(f'cache/orig{day}/{kind}_{seg}.txt')
        if not path.exists():
            m=fit(a,kind,seg)
            m.save_model(str(path))
        return lgb.Booster(model_file=str(path))
    base=predict(score('lambdarank'),x)
    report('archive',base)
    report('retrieval',x[:,0])
    rank=paired([score('lambdarank',i) for i in range(2)],x)
    report('slots',rerank_slots(n,x,base,rank))
    report('slots_blend',rerank_slots(n,x,base,rank+base))
    clf=predict(score('binary'),x)
    report('binary',clf)
    split=paired([score('binary',i) for i in range(2)],x)
    report('split_binary',split)
    report('split_binary_blend',.5*split+.5*clf)
    report('rank_xendcg',predict(score('rank_xendcg'),x))

if __name__=='__main__':
    for d in sys.argv[1:]:
        day=int(d)
        compare(day,[5,3] if day==2 else [5,3,2])



