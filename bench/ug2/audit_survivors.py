"""Post-selection diagnostic. No training or model changes."""
import json,csv
from collections import Counter,defaultdict
c=defaultdict(Counter)
for a,b in zip(map(json.loads,open('runs/joint/joint.model')),map(json.loads,open('runs/joint/joint.eval')),strict=True):
    f={i['n']:i['fast']['fit'] for i in a['rows'] if i['arm']=='split'}
    for t in b['scores']:
        if t['arm']!='split' or t['regime']!='long':continue
        labels=t['count'];n=f[labels]
        key=('repeated' if b['repeated'] else 'unique','repeated' if t['tied'] else 'unique',labels,'1' if n==1 else ('2–10' if n<=10 else '11+'))
        z=t['out']
        c[key].update(seeds=1,perfect=z['refs']==z['n'],fit_terms=n,payload=z['correct'],refs=z['refs'],tests=z['n'])
with open('tables/joint/survivors.csv','w',newline='') as out:
    w=csv.writer(out)
    co=['seeds','perfect','fit_terms','payload','refs','tests']
    w.writerow(['train','test','n','term_count',*co])
    for key,v in sorted(c.items()):w.writerow([*key,*[v[i] for i in co]])
