"""Read only the frozen Rust results. Report counts and paired differences by layout."""
from collections import Counter,defaultdict
from pathlib import Path
import csv,itertools,json,math,statistics,sys
r,d=map(Path,sys.argv[1:3]);group=sys.argv[3];d.mkdir(exist_ok=True,parents=True)
def table(name,h,rows):
    with (d/(name+'.csv')).open('w',newline='') as f:
        w=csv.writer(f);w.writerow(h);w.writerows(rows)
def add(store,key,**kwargs):store[key].update(kwargs)
scores,src,cost,ident,diff=map(lambda _:defaultdict(Counter),range(5))
paired=defaultdict(list)
for line,row in itertools.zip_longest(open(r/(group+'.model')),open(r/(group+'.eval'))):
    a,b=map(json.loads,(line,row));assert a['cfg']['seed']==b['seed']
    ids=[tuple(y['library']) for y in a['arms']]
    add(ident,tuple(ids),seeds=1,differing=a['distinct'],n=a['cfg']['sources']*a['cfg']['source_n'])
    for x in b['source_test']:
        add(src,(x['k'],),**{u:v for u,v in x['out'].items() if u!='selected'})
    for k,t in enumerate(a['targets']):
        for arm,fs in t['fits'].items():
            for n,f in zip(t['sizes'],fs):
                add(cost,(k,n,arm),seeds=1,fit=int(f['program'] is not None),tokens=len(f['program'] or []),**{u:int(v) for u,v in f.items() if u!='program'})
    local=defaultdict(list)
    for panel in b['results']:
        k=panel['condition'];reg=panel['regime']
        if k==0:add(diff,(reg,),n=a['cfg']['examples'],different=panel['different'])
        for item in panel['rows']:
            o=item['out'];arm=item['name'];n=item['n']
            add(scores,(reg,k,n,arm),seeds=1,perfect=int(o['refs']==o['n']),**{u:v for u,v in o.items() if u!='selected'})
            local[(reg,n,arm)].append(o['refs']/o['n'])
    for (reg,n,arm),v in local.items():
        for k in [0,1,2]:
            contrast=[p-q for p,q in zip(local[(reg,n,'library')],v)]
            paired[(reg,k,n,arm)].append(statistics.mean(contrast) if k==2 else contrast[k])
for name,h,x in [('scores',['regime','k','labels','arm'],scores),('source',['k'],src),('cost',['k','labels','arm'],cost),('ids',['all','alternate'],ident),('diff',['regime'],diff)]:
    cols=sorted(set().union(*x.values()))
    table(name,h+cols,[list(key)+[x[key][j] for j in cols] for key in sorted(x)])
def stats(v):
    m=statistics.mean(v);rad=1.96*statistics.stdev(v)/math.sqrt(len(v))
    return [len(v),sum(x>0 for x in v),sum(x<0 for x in v),m,m-rad,m+rad]
table('paired',['regime','k','labels','versus','pairs','wins','losses','delta','lo','hi'],[list(key)+stats(v) for key,v in sorted(paired.items())])
