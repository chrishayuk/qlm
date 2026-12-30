import json,sys,pathlib as pl,csv,collections as c,itertools,statistics as st
root=pl.Path(sys.argv[1]);dst=pl.Path(sys.argv[2]);dst.mkdir(exist_ok=True)
def table(name,head,rows):
    with open(dst/(name+'.csv'),'w',newline='') as f:
        w=csv.writer(f);w.writerow(head);w.writerows(rows)
def save(name,head,rows):
    fields=sorted(next(iter(rows.values())))
    table(name,head+fields,[list(i)+[z[k] for k in fields] for i,z in sorted(rows.items())])
scores=c.defaultdict(c.Counter)
cost=c.defaultdict(c.Counter)
index=c.defaultdict(c.Counter)
primitives=[];library=[];paired=c.defaultdict(dict)
for x,y in itertools.zip_longest(*[map(json.loads,open(root/('links.'+k))) for k in ['model','eval']]):
    seed=y['seed'];assert seed==x['spec']['seed']
    for k,(pat,q,left,right) in y['dictionary'].items():
        primitives.append((seed,k,pat,q,left,right))
    for name,ids in sorted(x['library'].items()):library.append((seed,name,len(ids),str(ids)))
    for p in y['panels']:
        for a,n,num in p['entries']:
            row=p['scores'][num]
            key=p['depth'],n,p['kind']
            scores[(*key,a)].update({k:v for k,v in row.items() if k!='selected'})
            scores[(*key,a)].update(worlds=1,perfect=int(row['n']==row['correct']))
            paired[(*key,seed)][a]=row['correct']/row['n']
    for set_ in x['sources']+x['targets']:
        h=len(set_['scene']['offsets'])
        for name,(nodes,edges,us) in zip(['full','library','union'],set_['index']):
            index[h,name].update(worlds=1,nodes=nodes,edges=edges,us=us)
        for a,fits in set_['fits'].items():
            for n,f in zip(set_['sizes'],fits):
                v=f.pop("program")
                cost[h,n,a].update(f)
                cost[h,n,a].update(fits=int(v is not None),worlds=1,length=len(v or []),size=len(json.dumps(v)) if v else 0)
save('scores',['depth','count','test','arm'],scores)
save('cost',['depth','count','arm'],cost)
save('index',['depth','index'],index)
table('primitives',['seed','operator','patterns','queries','left','right'],primitives)
table('library',['seed','arm','count','ids'],library)
pairs=c.defaultdict(list)
for (h,n,g,seed),values in paired.items():
    for a in values:
        if 'library' in values:pairs[h,n,g,a].append(values['library']-values[a])
stats=[]
for k,v in sorted(pairs.items()):
    m=st.mean(v)
    w=2*st.stdev(v)/(len(v)**.5) if len(v)>1 else 0
    stats.append([*k,len(v),m,m-w,m+w,sum(x>0 for x in v),sum(x<0 for x in v)])
table('paired',['depth','count','test','comparison','clusters','library_advantage','low','high','wins','losses'],stats)
