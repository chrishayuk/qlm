"""Aggregate further diagnostics without refitting any program."""
import pathlib as pl,json,collections as c,statistics as st,sys,itertools
d=pl.Path('runs/revision')
output=pl.Path(sys.argv[1])
values={}
for noise in [0,1]:
    models=[json.loads(z) for z in open(d/f'd{noise}.model')]
    first=[m for m in models if m['spec']['world']['family']=='one']
    contradicted=[m for m in first if not m['stages'][-1]['choices']['reject']['code']]
    normalized=c.Counter()
    path_uses=c.Counter()
    extra=c.Counter()
    for m in models:
        arm=m['stages'][-1]['choices']['grow']
        v=arm['code']
        if not v:continue
        normalized[str(v['jump'])]+=1
        path_uses[m['spec']['world']['family'],v['jump']]+=1
        extra['bytes']+=arm['bytes'];extra['usable']+=1
        extra['max_size']=max(extra['max_size'],arm['bytes'])
    def count(modes,fn):return sum(fn(m) for m in modes)
    def size(m):return len(json.dumps(m['initial'],separators=(',',':')))
    out=dict(archive=dict(total=len(first),contradictions=len(contradicted),min_count=min(len(x['initial']) for x in first),max_count=max(len(x['initial']) for x in first),num_paths=sum(len(x['initial']) for x in first),total_bytes=sum(map(size,first)),max_bytes=max(map(size,first)),mean_bytes=st.mean(map(size,first))),jump_counts=normalized,program=extra)
    for arm in ('tier','restore','forget','refit','reject'):
        choices=[m['stages'][-1]['choices'][arm] for m in contradicted]
        out[arm]=dict(restored=sum(bool(x['code']) for x in choices),
                      old_hits=sum(x['retained'] for x in choices),
                      new_hits=sum(x['new_hits'] for x in choices))
    out['evidence']={}
    for k in range(6):
        z=c.Counter()
        for m in models:
            s=m['stages'][k]
            z.update(restore=bool(s['old_survivors']),forced=not s['old_survivors'],
                   empty=s['choices']['grow']['code'] is None,cut=s['choices']['grow']['cost']['cut'])
        out['evidence'][1<<k]=z
    values[noise]=out
print(json.dumps(values[1]))
with output.open('w') as f:json.dump(values,f,indent=2)
