from pathlib import Path
import csv,itertools,json,sys,statistics,math
from collections import defaultdict,Counter
r,d=map(Path,sys.argv[1:]);d.mkdir(exist_ok=True,parents=True)
scores=defaultdict(Counter);fits=defaultdict(Counter);diff=defaultdict(list)
for u,v in itertools.zip_longest(open(r/'joint.model'),open(r/'joint.eval')):
    a,b=map(json.loads,(u,v));s=a['input']['base']
    assert (s['seed'],a['input']['repeated'])==(b['seed'],b['repeated'])
    group='repeated' if b['repeated'] else 'unique'
    for rec in a['rows']:
        f=rec['fast'];p=rec['plain'];c=rec['n']
        z=dict(n=1,fit=int(f['fit']!=0),survivors=f['fit'],only_one=int(f['fit']==1),timed_us=f['us'],reads=f['reads'],slots=f['slots'],pairs=f['visits'],rank_us=rec['rank_us'],rank_checks=rec['rank_checks'],compile_us=a['compile_us'],nodes=a['nodes'],edges=a['edges'])
        if p is not None:
            assert f['fit']==p['fit'] and f['program']==p['program']
            z.update(naive_us=p['us'],naive_reads=p['reads'],naive_triples=p['visits'],faster=int(f['us']<p['us']))
        fits[group,c,rec['arm']].update(z)
    local={}
    for row in b['scores']:
        o=row['out'];key=group,row['regime'],'repeated' if row['tied'] else 'unique',row['count'],row['arm']
        scores[key].update(seeds=1,perfect=int(o['refs']==o['n']),**{k:v for k,v in o.items() if k!='selected'})
        local[key]=o['refs']/o['n']
    for key,x in local.items():
        diff[key].append(local[(*key[:-1],'split')]-x)
h=['train','regime','test','labels','arm']
for name,cols,x in [('scores',h,scores),('fits',['train','labels','arm'],fits)]:
    with open(d/(name+'.csv'),'w',newline='') as f:
        fields=sorted(set().union(*x.values()))
        w=csv.writer(f);w.writerow(cols+fields)
        for k,v in sorted(x.items()):w.writerow([*k,*[v[c] if c in v else '' for c in fields]])
with open(d/'paired.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(h+['delta','lo','hi','wins','losses'])
    for k,v in sorted(diff.items()):
        m=statistics.mean(v);r=1.96*statistics.stdev(v)/math.sqrt(len(v))
        w.writerow([*k,m,m-r,m+r,sum(x>0 for x in v),sum(x<0 for x in v)])
