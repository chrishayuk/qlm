"""Fresh follow-up. Pool generation and policy remain inside Rust."""
from run import *
out.mkdir()
write(out/'screen.json',[dict(prompt='k',answer='k')])
for i in range(16):
    seed=837311+i*547
    d=out/str(seed)
    d.mkdir()
    for task in ['second','third','first']:
        docs=list(rows(seed,range(7),task,'distinct'))
        docs+=list(rows(seed+100,[4,5,6,7],task,'mixed'))
        docs+=list(rows(seed+200,[4,6],task,'alias'))
        write(d/(task+'.json'),docs)
        for mode in ['sparse','dense']:
            tag=task+'-'+mode
            dest=d/tag
            spec=f"{mode},{seed},1000,50000,{out/'screen.json'},{bank/'prior'}"
            argv=[fit,bank/'shell',bank/'probe',d/(task+'.json'),dest,'32','6','4','128','200000','--schedule='+spec,bank/'other',bank/'ambiguous',bank/'warm']
            start=time.perf_counter()
            with dest.with_suffix('.fit').open('wb') as f,dest.with_suffix('.log').open('wb') as g:
                subprocess.run(argv,stdout=f,stderr=g,check=True,timeout=120)
            with (out/'cost.jsonl').open('a') as f:
                print(json.dumps(dict(seed=seed,tag=tag,seconds=time.perf_counter()-start,rss=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)),file=f)
    print(seed,flush=True)
write(out/'seal.json',{str(f.relative_to(out)):digest(f) for f in out.rglob('*') if f.is_file()})
