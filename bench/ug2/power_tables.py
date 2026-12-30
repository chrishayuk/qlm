import csv,itertools,json,pathlib as pl,statistics as st,collections as c
summary=[]
for base,file in [('square','properties'),('power','frozen')]:
    out=pl.Path('tables')/base;out.mkdir(exist_ok=True)
    d=pl.Path('runs')/base
    metrics=c.defaultdict(c.Counter);times=c.defaultdict(list)
    for stage in ('model','retrain'):
        for x in map(json.loads,open(d/(file+'.'+stage))):
            if base=='square':
                pairs=[(str(p['bound']),p) for p in x['panels']]
            else:
                pairs=[(x['law'],x),('fast_first_'+str(x['fast_first']),x),('all',x)]
            for tag,p in pairs:
                k=(stage,tag)
                a=p['base_us'];b=p['power_us']
                metrics[k].update(count=1,normal_us=a,power_us=b,normal_nodes=p.get('base_nodes',p.get('nodes')),
                       power_nodes=p.get('short_nodes',p.get('power_nodes')),slots=p.get('cells',p.get('checked')),
                       pairs=p.get('pairs',0),decisions=p.get('decisions',0),faster=b<a)
                times[k].append(a/b)
    fields=sorted(next(iter(metrics.values())))
    with open(out/'times.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['run','panel',*fields,'pooled_speedup','median_speedup'])
        for k,v in sorted(metrics.items()):
            w.writerow([*k,*[v[f] for f in fields],v['normal_us']/v['power_us'],st.median(times[k])])
