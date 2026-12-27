"""Data selection and overlap audit. No fitting."""
import re,hashlib,sys,collections,json
from pathlib import Path
source,out,previous=map(Path,sys.argv[1:])
def read(split):
    p=source/(split+'.txt')
    ids=Path(str(p)+'.story')
    groups=collections.defaultdict(list)
    for sentence,i in zip(p.read_text().splitlines(),ids.read_text().splitlines(),strict=True):
        groups[int(i)].extend(re.findall(r"[^\W\d_]+(?:['’\-][^\W\d_]+)*",sentence))
    assert sorted(groups)==list(range(len(groups)))
    for f in (p,ids):print(f.name,hashlib.sha256(f.read_bytes()).hexdigest())
    return list(groups.items())
def save(rows,name,limit=None):
    p=out/(name+'.txt')
    with p.open('x') as f:
        for i,w in rows:print(' '.join(w[:limit]),file=f)
    (out/(name+'.ids')).write_text(''.join(str(i)+'\n' for i,_ in rows))
    print(name,len(rows),sum(len(x[:limit])for _,x in rows),hashlib.sha256(p.read_bytes()).hexdigest())
train,dev=read('train'),read('dev')
pool=train[:16384]
cal=[x for x in train[16384:] if len(x[1])>=64][:768]
held=[x for x in dev if len(x[1])>=64][:288]
save(pool,'pool')
save(cal[:512],'cal',64);save(cal[512:],'screen',64)
save(held[:32],'smoke',64);save(held[32:],'test',64)
def spans(w,n):return zip(*(w[i:] for i in range(n)))
for n in (10,32):
    segments=set(s for _,w in held[32:]for s in spans(w[:64],n))
    seen=set()
    for _,w in pool+cal:seen.update(s for s in spans(w,n) if s in segments)
    print(n,len(segments),len(seen),'affected test windows',sum(any(s in seen for s in spans(w[:64],n))for _,w in held[32:]))
# Extra transfer experiment. Whole documents are independent. Tokens supplied in v0.5.
parts={p.stem:p.read_text().splitlines() for p in sorted(previous.glob('pg*.words'))}
save([(name,w[:2048])for name,w in parts.items()],'other_memory')
save([(name+'-'+str(j),w[j:j+64])for name,w in parts.items()for j in range(2048,4096,64)],'other_test')
