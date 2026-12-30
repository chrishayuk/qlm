import json,sys,pathlib,csv,collections as c
d=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);out.mkdir(exist_ok=True)
stats=c.defaultdict(c.Counter)
for x in map(json.loads,open(d/'links.model')):
    for g in x['conditions']:
        for arm,v in g['rows'].items():
            stats[g['kind'],arm].update(v)
with open(out/'perturb.csv','w',newline='') as f:
    w=csv.writer(f)
    keys=sorted(next(iter(stats.values())))
    w.writerow(['test','arm']+keys)
    for k,v in sorted(stats.items()):w.writerow([*k,*[v[j] for j in keys]])
