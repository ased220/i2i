from pathlib import Path
import sys,time
import duckdb,numpy as np
sys.path.insert(0,'archive/6800ce7c')
from recsys.snapshot import build
def run(day):
    root=Path('cache')/f'orig{day}'
    if not (root/'total').exists():
        build(Path('data'),root,day,5)
    print(day,'snapshot', (root/'total').read_text(),time.ctime())
    db=duckdb.connect(config={'threads':5,'memory_limit':'2800MB','preserve_insertion_order':False})
    def dump(name,q):
        d=db.execute(q).fetchnumpy()
        a=np.column_stack(list(d.values()))
        assert a.dtype==np.int32
        a.tofile(root/(name+'.bin'))
    db.execute(f"create table cat as from '{root}/items.parquet'")
    db.execute(f"create table q as from '{root}/queries.parquet'")
    dump('q','select g,u,a from q join cat on i=a order by g,u,a')
    dump('cat','select g,i,l from cat order by g,i')
    if day:
        dump('truth','select u,a,unnest(targets) from q')
    def offsets(name,width):
        arr=np.memmap(root/(name+'.bin'),dtype='i4',mode='r').reshape(-1,width)
        g,idx,n=np.unique(arr[:,0],return_index=True,return_counts=True)
        return dict(zip(g,zip(idx,n)))
    cat=offsets('cat',3)
    req=offsets('q',3)
    with (root/'index.txt').open('w') as f:
        for j in range(64):
            name=f'h{j}'
            dump(name,f"""select g,u,i,age,k::int from '{root}/events/shard={j}/*.parquet'
            join (from cat where shard={j}) using(i) order by g,u,age,i,k""")
            for g,span in offsets(name,5).items():
                if g in req:
                    print(g,j,*span,*cat[g],*req[g],file=f)
    print(day,'ready',time.ctime())
for d in sys.argv[1:]:run(int(d))
