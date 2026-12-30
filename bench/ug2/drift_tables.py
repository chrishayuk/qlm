import json,pathlib,sys,statistics as st,collections as c,csv,itertools
d=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);out.mkdir(exist_ok=True)
scores=c.defaultdict(c.Counter);points=c.defaultdict(list);lifts=c.defaultdict(list)
for m,y in itertools.zip_longest(*[map(json.loads,open(d/('stream.'+k))) for k in ['model','eval']]):
    assert m['s']['seed']==y['seed']
    a,b=y['span'];n=m['s']['n'];per=y['tests']
    assert m['runs']['switch']['decisions']==m['runs']['burst']['decisions']
    for name,entries in y['reports'].items():
        for arm,z in entries.items():
            ids=m['runs'][name]['decisions'][arm]
            hits=z['hits'];acc=sum(hits)/(n*per)
            if name=='switch':
                assert sum(hits[a:b])+sum(y['reports']['burst'][arm]['hits'][a:b])<=(b-a)*per
            stats=scores[name,arm]
            stats.update(worlds=1,total=n*per,exact=sum(hits),refusal=z['null'],changed=sum(x!=i for x,i in zip(ids,ids[1:])),
                initial=sum(hits[:a]),initial_n=a*per,middle=sum(hits[a:b]),middle_n=(b-a)*per,final=sum(hits[b:]),final_n=(n-b)*per,
                first4=sum(hits[a:a+4]),last4=sum(hits[b:b+4]),old=sum(z['base'][a:b]),saved=sum(z['snapshot'][a:b]),
                retained=sum(z['base'][b:]),archive=len(m['paths']))
            points[name,arm].append(acc)
            lifts[name,arm].append(sum(entries['adaptive']['hits'])/(n*per)-acc)
keys=sorted(next(iter(scores.values())))
with open(out/'scores.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['case','arm','acc','adaptive_minus_arm','lo','hi']+keys)
    for k,v in sorted(scores.items()):
        delta=st.mean(lifts[k]);width=1.99*st.stdev(lifts[k])/len(lifts[k])**.5
        w.writerow([*k,st.mean(points[k]),delta,delta-width,delta+width]+[v[j] for j in keys])
