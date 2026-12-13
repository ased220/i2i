from split5 import *
from folds5 import read,boundaries
import csv
import duckdb
import time
sys.path.insert(0,str(archive))
from recsys.verify import check

def files(stream):
    root=Path('cache/orig0')
    pending=set(np.loadtxt(root/'index.txt',dtype='i4')[:,0].tolist())
    while pending:
        before=len(pending)
        for g in sorted(pending):
            try:
                block=read(root/'rows'/f'{g}.bin')
            except (FileNotFoundError,PermissionError):
                continue
            pending.remove(g)
            if len(block):yield block
        if before==len(pending):
            if not stream:raise RuntimeError('missing rows')
            time.sleep(3)

def train_final(mode,out):
    a=load([5,3,2,1])
    specs={
        'slots':[('lambdarank',0),('lambdarank',1)],
        'slots_blend':[('lambdarank',0),('lambdarank',1)],
        'split_binary':[('binary',0),('binary',1)],
        'split_binary_blend':[('binary',0),('binary',1),('binary',None)],
        'binary':[('binary',None)],
        'rank_xendcg':[('rank_xendcg',None)]
    }
    for obj,seg in specs[mode]:
        fit(a,obj,seg).save_model(str(out/f'{obj}_{seg}.txt'))

def generate(mode,out,stream):
    def get(kind,seg=None):
        return lgb.Booster(model_file=str(out/f'{kind}_{seg}.txt'))
    models={}
    if mode.startswith('slots'):
        models['main']=lgb.Booster(model_file=str(archive/'ranker.txt'))
        models['pair']=[get('lambdarank',i) for i in [0,1]]
    elif mode.startswith('split_binary'):
        models['pair']=[get('binary',i) for i in [0,1]]
        if mode.endswith('blend'):models['main']=get('binary')
    else:models['main']=get(mode)
    with duckdb.connect() as db:
        reference={(u,i):ids for u,i,ids in db.execute("""select user_id,anchor_item_id,item_ids
          from 'data/requests.parquet' join read_csv('archive/6800ce7c/answer.csv',all_varchar=true)
          using(request_id)""").fetchall()}
    parity=[0,0,0]
    def score(a):
        meta=a[:,:3].view('i4')
        x=np.ascontiguousarray(a[:,3:])
        first=boundaries(meta[:,:2])
        sizes=np.diff(np.r_[first,len(a)])
        assert sizes.max()<=100
        if 'main' in models:base=predict(models['main'],x)
        if 'pair' in models:other=paired(models['pair'],x)
        if mode.startswith('slots'):
            val=rerank_slots(sizes,x,base,other+base if mode.endswith('blend') else other)
        elif mode.startswith('split_binary'):
            val=other+base if mode.endswith('blend') else other
        else:val=base
        for j,k in zip(first,sizes):
            u,i=meta[j,:2]
            ids=meta[j:j+k,2][np.argsort(-val[j:j+k],kind='stable')[:10]]
            if mode.startswith('slots') and (int(u),int(i)) in reference:
                orig=np.argsort(-base[j:j+k],kind='stable')[:10]
                reordered=np.argsort(-val[j:j+k],kind='stable')[:10]
                assert np.array_equal(x[j+orig,seen_idx],x[j+reordered,seen_idx])
                parity[0]+=1
                parity[1]+=int(reference[int(u),int(i)]==' '.join(map(str,meta[j+orig,2].tolist())))
                parity[2]+=int(ids[0]!=meta[j+orig[0],2])
            yield (int(u),int(i)),' '.join(map(str,ids.tolist()))
    batch=[];size=0;ans={}
    for block in files(stream):
        batch.append(block);size+=len(block)
        if size>=300000:
            ans.update(score(np.concatenate(batch)))
            batch=[];size=0
            print('scored',len(ans),flush=True)
    if batch:ans.update(score(np.concatenate(batch)))
    print("checked, identical archive, changed first",parity)
    assert len(ans)==539097
    with duckdb.connect() as db:
        for suff in ['','_extra']:
            with (out/f'answer{suff}.csv').open('w',encoding='utf-8',newline='') as f:
                w=csv.writer(f,lineterminator='\n')
                w.writerow(['request_id','item_ids'])
                for rid,u,a in db.execute(f"select request_id,user_id,anchor_item_id from 'data/requests{suff}.parquet' order by request_id").fetchall():
                    w.writerow([rid,ans.get((u,a),'')])
    print(check(Path('data'),out))
if __name__=='__main__':
    mode=sys.argv[1]
    out=Path('split_result')/mode
    out.mkdir(parents=True,exist_ok=True)
    if '--reuse' not in sys.argv:train_final(mode,out)
    if '--train-only' not in sys.argv:generate(mode,out,'--stream' in sys.argv)
