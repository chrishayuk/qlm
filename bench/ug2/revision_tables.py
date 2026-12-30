"""Observation-level scores. Inferential unit is a paired layout seed."""
import json,pathlib as pl,sys,statistics as st,collections as c,csv,itertools
d=pl.Path(sys.argv[1])
out=pl.Path(sys.argv[2])
out.mkdir(exist_ok=True)
pool=c.defaultdict(c.Counter)
costs=c.defaultdict(c.Counter)
seeds=c.defaultdict(c.Counter)
cases=[]
def emit(name,head,rows):
    with open(out/(name+'.csv'),'w',newline='') as f:
        w=csv.writer(f);w.writerow(head);w.writerows(rows)
for fn in sorted(d.glob('*.model')):
    for x,y in itertools.zip_longest(map(json.loads,open(fn)),map(json.loads,open(fn.with_suffix('.eval')))):
        world=x['spec']['world']
        assert world==y['world']
        seed,law,rep=map(world.get,('seed','family','noise'))
        for i,step in enumerate(x['stages']):
            n=step['n']
            for arm,ch in step['choices'].items():
                info=ch['cost']
                count=dict(info,worlds=1,basis_us=step['basis_us'],fresh_us=step['fresh_us'],initial_us=x['initial_us']+x['initial_cost']['us'],size=ch['bytes'],initial=len(x['initial']),left=len(step['old_survivors']),fit=ch['code']!=None,new_hits=ch['new_hits'],retained=ch['retained'],prior=x['spec']['prior'],total_updates=n,verify_us=ch['us'])
                for fam in (law,'total'):costs[(rep,fam,n,arm)].update(count)
            for reg,panel in y['panels'].items():
                assert panel['stages'][i]['n']==n
                for arm,num in panel['stages'][i]['choices'].items():
                    e=panel['programs'][num]
                    counts={k:v for k,v in e.items() if k!='pred'}
                    counts.update(perfect=int(e['hits']==e['n']),worlds=1)
                    for fam in (law,'total'):
                        pool[(rep,fam,n,arm,reg)].update(counts)
                        if reg in ['long','iid','absent','relocate']:
                            seeds[(rep,fam,n,arm,reg,seed)].update(hits=e["hits"],n=e["n"])
for name,keys,rows in [('scores',['rep','law','update','arm','regime'],pool),('cost',['rep','law','update','arm'],costs)]:
    fields=sorted(next(iter(rows.values())))
    emit(name,keys+fields,[list(i)+[row[k] for k in fields] for i,row in sorted(rows.items())])
seed_ids=sorted(set(t[-1] for t in seeds))
pairs=[]
for i in sorted(set(t[:3]+t[4:5] for t in seeds)):
    r,f,n,g=i
    for a,b in [('grow','first'),('grow','first_plus'),('grow','restore'),('grow','minimal'),('restore','tier'),('restore','frozen'),('restore','forget'),('budget','random')]:
        diffs=[]
        for s in seed_ids:
            x,y=[seeds[r,f,n,arm,g,s] for arm in [a,b]]
            diffs.append((x['hits']-y['hits'])/x['n'])
        if len(diffs)>1:
            m=st.mean(diffs)
            half=1.99*st.stdev(diffs)/len(diffs)**.5
            pairs.append([*i,a,b,len(diffs),m,m-half,m+half,sum(v>0 for v in diffs),sum(v<0 for v in diffs)])
emit('paired',['rep','law','update','regime','a','b','seeds','difference','low','high','wins','losses'],pairs)
