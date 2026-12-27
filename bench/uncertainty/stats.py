"""Audit seals and aggregate terminal scores. No output feeds back into fit."""
import csv,hashlib,json,math,collections,sys
from pathlib import Path
a=Path(sys.argv[1])
read=lambda p:json.loads(p.read_text())
groups=collections.defaultdict(list)
def metric(k,g):
    n=len(g)
    return [n,sum(x[0]for x in g)/n,sum(x[1] for x in g)/n,*[sum(x[t] for x in g)for t in range(2,len(g[0]))]]
def summarise(src,case,arm,kind,n,rows):
    for y,out in rows:
        for m,r in out.items():
            prob=r[0]
            assert 0<prob<=1.00000001
            special=kind!='synthetic'
            w=(not special or y<n-2)
            end=(special and y==n-1)
            best=r[2] if len(r)>2 and special else r[1]
            hit=w and y==best
            result=(-math.log2(prob),r[4]if len(r)>2 else 0,w,hit,end,end and r[1]==y,special and r[1]==n-1,not w and not end, -math.log2(prob) if w else 0)
            for label in [case,'ALL']:groups[src,kind,arm,label,m].append(result)
def gather():
    main=a/'main'
    for rel,h in read(main/'seal.json').items():assert hashlib.sha256((main/rel).read_bytes()).hexdigest()==h
    costs=collections.Counter()
    for j in (main/'jobs.jsonl').read_text().splitlines():
        job=json.loads(j);costs[job['cmd']]+=job['seconds'];costs['maxrss']=max(costs['maxrss'],job['maxrss'])
        assert job['code']==0
    print(costs)
    for d in sorted(p for p in main.iterdir() if p.is_dir()):
        kind='synthetic' if d.name.isnumeric()else d.name.rsplit('-',1)[1]
        f=read(d/'learn/fitted.json');n=f['width'];w=f['weights']['soft'];k=len(w)-64
        truth=read(d/'source/truth.json') if kind=='synthetic' else None
        tag=(truth['a'],truth['b'])if truth else '-'
        print(d.name,'train',f['n'],'memory',f['memory_bytes'],'oracle',tag,'top two',sorted(range(64),key=lambda i:-w[i+k])[:2],'read mass',round(sum(w[k:]),5),'hard',f['weights']['hard'].index(1),'cost10',f['weights']['cost10'].index(1))
        for arm in (['test'] if truth else ['test','cross']):
            log=read(d/arm/'scores.json'); rows=log['scores']
            assert len(rows)==sum(len(t)if not truth else 1 for t in read(d/'source/test.json'))
            if truth:
                for (y,m),p in zip(rows,truth['probs'],strict=True):
                    best=max(range(len(p)),key=p.__getitem__)
                    m['teacher']=[p[y],best,best,p[-1],sum(z*z for z in p)+1-2*p[y]]
            summarise('fixed',d.name,arm,kind,n,rows)
    for d in sorted((a/'recent').iterdir()):
        kind=d.name.rsplit('-',1)[1];n=130 if kind=='word'else 66
        summarise('rolling',d.name,'test',kind,n,read(d/'test.json'))
gather()
w=csv.writer((a/'summary.csv').open('w'))
w.writerow('protocol kind arm case method n bits brier_or_zero lexical hits ends end_hits end_top other lexical_bits_total'.split())
for key,g in sorted(groups.items()):
    row=metric(key,g);w.writerow([*key,*row])
    if key[3]=='ALL' and (key[2]=='test'or key[-1]in ['memory','soft']):print(*key[1:3],key[-1],row[0],round(row[1],6),round(row[2],5),*row[3:9])
