from pathlib import Path
import csv,itertools,json,sys
from collections import defaultdict,Counter
r,d=map(Path,sys.argv[1:]);d.mkdir(exist_ok=True,parents=True)
scores=defaultdict(Counter);fits=defaultdict(Counter);seq=[]
for u,v in itertools.zip_longest(open(r/'edits.model'),open(r/'edits.eval')):
    a,b=map(json.loads,(u,v))
    s=a['s'];assert (s['seed'],s['tied'])==(b['seed'],b['tied'])
    group='shift' if s.get('unanchored') else ('aligned' if s['tied'] else 'offset')
    for name,rows in a['fits'].items():
        for n,t in zip(s['counts'],rows):
            ops=t['program'] or []
            rank=a.get('ranks',{}).get(name,[{} for _ in s['counts']])[s['counts'].index(n)]
            fits[(group,n,name)].update(rank_us=rank.get('us',0),checks=rank.get('checks',0),seeds=1,hit=int(bool(ops)),n_ops=len(ops),available=len(rank.get('subset',a['allow'].get(name,[]))),nodes=a['nodes'],edges=a['edges'],compile_us=a['compile_us'],**{k:int(v) for k,v in t.items() if k!='program'})
            if n==s['counts'][-1]:
                seq.append([s['seed'],group,*b['world'],name,ops,[[a['ops'][o]['before'],a['ops'][o]['jump']] for o in ops]])
    for row in b['scores']:
        o=row['out'];key=group,row['regime'],row['count'],row['arm']
        scores[key].update(seeds=1,perfect=int(o['refs']==o['n']),**{k:v for k,v in o.items() if k!='selected'})
for name,h,x in [('scores',['world','regime','labels','arm'],scores),('fits',['world','labels','arm'],fits)]:
    with open(d/(name+'.csv'),'w',newline='') as f:
        cols=sorted(set().union(*x.values()))
        w=csv.writer(f);w.writerow(h+cols)
        for k,v in sorted(x.items()):w.writerow([*k,*[v[c] for c in cols]])
with open(d/'programs.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['seed','world','entry','stride','direction','exit','arm','indices','moves']);w.writerows(seq)
