from tab import *
r,d=setup()
out=defaultdict(Counter);logs=[]
key=['k','n','labels','len','palate','erase','aliases','fast','cap']
for m,t in stream(r,'joint'):
 s=m['spec'];s.update(fast=s['budget']['fast'],cap=s['budget']['states']);f=m['fit'];z=out[tuple(s[k] for k in key)]
 z['count']+=1;z['total']+=s['tests'];z['fit']+=int(f['solution'] is not None);z[f['halt']+'_stops']+=1
 z.update({k:f[k] for k in ('states','links','signature_bytes','checks','trials','prep_us','us')})
 z.update({k:t[k] for k in ('complete','enum_us','recovered','work')})
 last=f['log'][-1]
 z['depth']+=last['length'];z['peak_pages']+=max(row['pages'] for row in f['log'])
 z['ways']+=last['matches'];z['pairs']+=last['pairs']
 for row in f['log']:
    z.update({k:row[k] for k in ['index_us','expand_us','join_us','visits']})
    logs.append([s['seed'],*[s[k] for k in key],*row.values()])
 if t['scores']:
    for name,grade in t['scores'].items():
        z.update({name+'_'+k:grade[k] for k in ('n','refs','hits','us','nodes')})
    z['disagreement']+=sum(x!=y for x,y in zip(t['scores']['last']['picks'],t['scores']['test']['picks']))
summarize(d,'scores',key,out)
write(d,'layers',['seed',*key,*last.keys()],logs)
cache={};checked=0
for m,t in stream(r,'joint'):
 s=m['spec'];f=m['fit']
 if s['budget']['states']!=140000:continue
 del s['budget']['fast']
 k=json.dumps(s,sort_keys=True)
 row=[f[w] for w in ['first','last','solution','halt']]+[[l['matches'] for l in f['log']]]
 if k in cache:
    assert cache.pop(k)==row,(s,row)
    checked+=1
 else: cache[k]=row
assert not cache
write(d,'parity',['paired_indices','invariant'],[[checked,'all lengths and counts, both witnesses, selected computation and stop']])
