from metrics import *
studies=summarize('quest')
out=co.defaultdict(dict)
for (g,p,m,b),samples in studies.items():
    if p.startswith('fit_'):continue
    assert not (samples.keys()&out[p,m,b].keys())
    out[p,m,b].update(samples)
with open('tables/questions.csv','w') as f:
    fields='used alive empty single identity available hit trace old mask false'.split()
    w=csv.writer(f);w.writerow(['law','method','budget','seeds',*fields])
    for key,v in out.items():
        assert len(v)==96
        w.writerow([*key,len(v),*[round(st.mean(r[k] for r in v.values()),4) if k in next(iter(v.values())) else '' for k in fields]])
from paired import compare
with open('tables/questions-paired.csv','w') as f:
    w=csv.writer(f);w.writerow('group law method budget group2 law2 method2 budget2 metric n delta low high wins losses'.split())
    v={('pooled',*k):x for k,x in out.items()}
    for alt in ('ordinary','both','either','local'):
        for m in ('random','rotate','sensitive','active','diverse','opposite'):
            j=3 if alt=='ordinary' else 6
            w.writerow(compare(v,('pooled',alt,'novel',j),('pooled',alt,m,j),'identity' if alt=='ordinary' else 'empty'))
print('policy ordinary recovery, then empty count per 96 ordered by law at 3/4/6/12')
for m in ('random','rotate','sensitive','active','diverse','opposite','novel'):
    print(m,round(sum(x['identity'] for x in out['ordinary',m,3].values())/100),*['/'.join(str(round(sum(x['empty'] for x in out[p,m,b].values())/100)) for b in (3,4,6,12)) for p in ('ordinary','both','either','local')])
