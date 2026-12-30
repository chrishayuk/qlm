import json,sys,pathlib as pl,csv,itertools,collections as c
d=pl.Path(sys.argv[1]);out=pl.Path(sys.argv[2]);out.mkdir(exist_ok=True)
scores=c.defaultdict(c.Counter)
cost=c.defaultdict(c.Counter)
def counts(t):
    if t==None or t=='Start':return 0
    if 'Apply' in t:return counts(t['Apply'][1])
    _,a,b=t['Split'];return 1+counts(a)+counts(b)
for x,y in itertools.zip_longest(*[map(json.loads,open(d/('wires.'+k))) for k in ['model','eval']]):
    assert x['spec']['seed']==y['seed'] and x['spec']['law']==y['law']
    for pane in y['results']:
        for n,name,idx in pane['entries']:
            v=pane['scores'][idx];z=v['grade']
            for law in ['total',y['law']]:
                current=scores[law,n,name,pane['test']]
                current.update({k:a for k,a in z.items() if k!='predictions'})
                current.update(worlds=1,perfect=z['refs']==z['n'],after=v['post'],possible=v['eligible'],nonnull=v['post_nonnull'])
    for n,arms in zip(x['spec']['prefixes'],x['arms']):
        for arm,f in arms.items():
            u=dict(f);t=u.pop('term')
            if arm=='revise' and arms['tied']['term']==None:
                for k in ['us','reads','attempts','duplicate','states']:u[k]+=arms['tied'][k]
            for law in ['total',y['law']]:
                v=cost[law,n,arm];v.update(u)
                v.update(worlds=1,initial_fit=x['initial']['term']!=None,fit=t!=None,splits=counts(t),size=len(json.dumps(t,separators=(',',':'))) if t else 0,
                         compile_us=x['compile_us'],nodes=x['nodes'],cells=x['cells'],trigger=arms['tied']['term']==None)
for name,cols,rows in [('cost',['law','extra','arm'],cost),('scores',['law','extra','arm','regime'],scores)]:
    fields=sorted(next(iter(rows.values())))
    with open(out/(name+'.csv'),'w',newline='') as f:
        w=csv.writer(f);w.writerow(cols+fields)
        for k,v in sorted(rows.items()):w.writerow([*k,*[v[j] for j in fields]])
