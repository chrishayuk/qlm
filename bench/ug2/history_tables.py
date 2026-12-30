import pathlib,sys,json,csv,collections as c
d=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);out.mkdir(exist_ok=True)
g=c.defaultdict(c.Counter);err=c.defaultdict(c.Counter)
for row in map(json.loads,open(d/'forks.model')):
    for law in (row['seed']['family'],'total'):
        for panel in row['panels']:
            k=panel['kind'];v=g[k,law];v.update(joint=panel['joint_groups'],tuples=panel['answers'],worlds=1)
            for t in panel['reads']:
                assert t['lanes']==len(t['certificates'])
                v.update(lanes=t['lanes'],direct=4096,us=t['us'],direct_us=t['direct_us'],calls=t['graph_calls'])
                if t['version']==4:v.update(latest=t['lanes'])
                if t['version']==1:v.update(oldest=t['lanes'])
            for e in panel['collapse']:
                for target in (e['to'],'any'):
                    err[k,law,e['start'],str(target)].update(n=e['total'],ref=e['wrong'],impure=e['impure'],value=e['wrong_payload'])
for name,cols,rows in [('product','kind law',g),('loss','kind law start target',err)]:
    fields=sorted(next(iter(rows.values())))
    with open(out/(name+'.csv'),'w',newline='') as f:
        w=csv.writer(f);w.writerow(cols.split()+fields)
        for key,a in sorted(rows.items()):w.writerow([*key,*[a[i] for i in fields]])
