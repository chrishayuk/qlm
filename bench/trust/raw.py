"""Recover unmasked source stories from the same cached snapshot."""
import pyarrow.parquet as pq, sys,re,itertools,hashlib
from pathlib import Path
source,out,previous=map(Path,sys.argv[1:])
def load(part,n):
    p=sorted(source.glob(part+'-*.parquet'))[0]
    print(part,p.name,p.resolve().name)
    rows=pq.ParquetFile(p).iter_batches(batch_size=1024,columns=['text'],use_threads=False)
    texts=itertools.islice(itertools.chain.from_iterable(batch.column(0).to_pylist() for batch in rows),n)
    return [(i,re.findall(r"[^\W\d_]+(?:['’\-][^\W\d_]+)*",s))for i,s in enumerate(texts)]
def save(rows,name,limit=None):
    p=out/(name+'.txt')
    with p.open('x')as f:
        for _,w in rows:print(' '.join(w[:limit]),file=f)
    (out/(name+'.ids')).write_text(''.join(str(i)+'\n' for i,_ in rows))
    print(name,len(rows),sum(len(x[:limit])for _,x in rows),hashlib.sha256(p.read_bytes()).hexdigest())
train,dev=load('train',20000),load('validation',1000)
pool=train[:16384]
cal=[x for x in train[16384:] if len(x[1])>=64][:768]
hold=[x for x in dev if len(x[1])>=64][:288]
assert (len(pool),len(cal),len(hold))==(16384,768,288)
save(pool,'pool');save(cal[:512],'cal',64);save(cal[512:],'screen',64)
save(hold[:32],'smoke',64);save(hold[32:],'test',64)
for name in ('other_memory','other_test'):
    for ext in ('txt','ids'):
        p=name+'.'+ext
        (out/p).write_bytes((previous/p).read_bytes())
