import json,collections as c,sys,csv,pathlib as pl,itertools
root=pl.Path(sys.argv[1]);out=pl.Path(sys.argv[2]);out.mkdir(exist_ok=True)
score=c.defaultdict(c.Counter);filters=c.defaultdict(c.Counter);source=c.defaultdict(c.Counter)
for m,y in itertools.zip_longest(*[map(json.loads,open(root/('filters.'+k))) for k in ['model','eval']]):
    assert m['study']['seed']==y['target']['seed']
    for a,v in m['arms'].items():
        equal=(v==m['arms']['library'])
        filters[a,].update(worlds=1,match=equal,retained=len(v)-2)
    for k,v in m['effects'].items():
        source[k,].update(v)
    for item in ['sparse','echo','target']:
        for p in y[item]['panels']:
            for a,n,i in p['entries']:
                row=p['scores'][i];z=score[item,p['kind'],n,a]
                z.update({k:v for k,v in row.items() if k!='selected'})
                z.update(worlds=1,perfect=(row['correct']==row['n']))
for name,head,results in [('scores','data kind count arm',score),('match','arm',filters),('source','data',source)]:
    fields=sorted(next(iter(results.values())))
    with open(out/(name+'.csv'),'w',newline='') as f:
        w=csv.writer(f);w.writerow(head.split()+fields)
        for key,v in sorted(results.items()):w.writerow([*key,*[v[k] for k in fields]])
