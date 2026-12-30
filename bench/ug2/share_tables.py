import json,pathlib,sys,csv,itertools,collections as c,statistics as st
root=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);out.mkdir(exist_ok=True)
scores=c.defaultdict(c.Counter)
fit=c.defaultdict(c.Counter)
paired=c.defaultdict(list)
for m,y in itertools.zip_longest(*[map(json.loads,open(root/('forks.'+k))) for k in ['model','eval']]):
    assert m['spec']['world']==y['world']
    law=y['world']['family'];seed=y['world']['seed']
    for f in (law,'total'):
        fit[f,].update(n=1,trained=y['trained'],train_hits=m['fit_n'],probes=m['ran'],probe_us=m['probe_us'],direct_us=m['direct_us'],fit_us=m['fit_us'])
    for panel in y['panels']:
        kind=panel['kind']
        mask=panel['oracle']
        active=next(t['result']['lanes'] for t in panel['entries'] if t['name']=='active' and t['n']==64)
        for entry in panel['entries']:
            name=entry['name'];n=entry['n'];z=entry['result']
            for f in (law,'total'):
                key=kind,f,n,name
                scores[key].update({k:v for k,v in z.items() if k!='groups'})
                scores[key].update(worlds=1,failed=z['wrong']!=0,misleading=z['wrong']>z['wrong_payload'],active_bits=mask.bit_count(),
                                   distinct=panel['distinct'],direct_us=panel['direct_us'],direct_calls=panel['direct_calls'],missing=panel['absent'])
            if n==64:paired[kind,name,seed].append(z['lanes']-active)
def table(name,header,rows):
    with open(out/(name+'.csv'),'w',newline='') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)
for name,key,rows in [('scores',['test','law','samples','method'],scores),('train',['law'],fit)]:
    fields=sorted(next(iter(rows.values())))
    table(name,key+fields,[list(k)+[r[a] for a in fields] for k,r in sorted(rows.items())])
pts=c.defaultdict(list)
for (g,a,s),v in paired.items():pts[g,a].append(st.mean(v))
rows=[]
for k,v in sorted(pts.items()):
    m=st.mean(v);w=2.07*st.stdev(v)/len(v)**.5 if len(v)>1 else 0
    rows.append([*k,len(v),m,m-w,m+w,sum(x>0 for x in v),sum(x<0 for x in v)])
table('paired',['test','other','seeds','other_minus_active','low','high','wins','losses'],rows)
