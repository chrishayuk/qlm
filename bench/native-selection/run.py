"""Fixture creation, process orchestration and independent verification. No policy code."""
import hashlib, json, os, random, resource, subprocess, sys, time
from pathlib import Path
fit,cli,bank,out=map(lambda x:Path(x).resolve(),sys.argv[1:5])
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):
    p.write_text(json.dumps(d,sort_keys=True)+'\n')
def rows(seed,lengths,which,kind):
    r=random.Random(seed)
    for n in lengths:
        a=[''.join(r.choices('abcdefghijklmnopqrstuvwxyz',k=9)) for _ in range(n)]
        if kind=='mixed' and n:
            a=r.choices(a,k=n)
        if kind=='alias':
            a[-2:]=[a[-3]]*2
        key=0 if which=='first' else -(3 if which=='third' else 2)
        yield dict(prompt=' '.join(a),answer=a[key] if n and n>=abs(key) else None)
def train():
    out.mkdir()
    write(out/'screen.json',[dict(prompt='z',answer='z')])
    for i in range(32):
        seed=521001+i*331
        d=out/str(seed)
        d.mkdir()
        for task in ['second','third','first','weak']:
            docs=list(rows(seed,range(7),task,'distinct'))
            if task!='weak':
                docs+=list(rows(seed+100,[4,5,6,7],task,'mixed'))
                docs+=list(rows(seed+200,[4,6],task,'alias'))
            write(d/(task+'.json'),docs)
        def launch(tag,task,imports,spec,steps,cap,work):
            dest=d/tag
            argv=[fit,bank/'shell',bank/'probe',d/(task+'.json'),dest,'32',str(steps),'4',str(cap),str(work)]
            if spec:argv+=['--schedule='+spec]
            argv+=[bank/p for p in imports]
            start=time.perf_counter()
            with dest.with_suffix('.fit').open('wb') as f,dest.with_suffix('.log').open('wb') as g:
                subprocess.run(argv,stdout=f,stderr=g,check=True,timeout=120)
            with (out/'cost.jsonl').open('a') as f:
                print(json.dumps(dict(seed=seed,tag=tag,task=task,imports=imports,seconds=time.perf_counter()-start,rss=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)),file=f)
        for task in ['second','third','first','weak']:
            for size in ([1,2,10,100,1000] if task=='second' else [100]):
                imports=['prior'] if size==1 else ['other','prior']
                if size>=10:imports+=['ambiguous']
                if task=='third':imports+=['warm']
                spec=f"tournament,{seed},{size},50000,{out/'screen.json'},{bank/'prior'}"
                launch(task+'-'+str(size),task,imports,spec,6,128,200000)
        if i<4:
            for mode,h in [('plain','-'),('order','prior'),('align','-'),('align','prior'),('random-align','-'),('direct','-'),('look','prior'),('look-align','prior'),('accept','-'),('accept','prior'),('accept','other'),('accept-all','prior')]:
                spec='' if mode=='plain' else f"{mode},{seed},"+('-' if h=='-' else str(bank/h))
                launch(mode+'_'+h,'second',['other','prior'][::1 if i%2==0 else -1],spec,4,100000,2000000)
        print(seed,flush=True)
    write(out/'seal.json',{str(f.relative_to(out)):digest(f) for f in out.rglob('*') if f.is_file()})
if __name__=='__main__':train()
