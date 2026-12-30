"""Post-hoc descriptive audits of Rust-scored paired interventions, no prediction."""
from tab import *
def records(name,stem):return stream(Path('runs')/name,stem)
d=Path('analysis');d.mkdir(exist_ok=True)
summary=Counter();edges=[];clusters=defaultdict(Counter);nonzero=defaultdict(Counter)
for m,y in records('fuse','fuse'):
    p={u['regime']:u['trials'][0] for u in y}
    q=m['rounds'][0];assert q['arm']=='bank'
    seed=m['cfg']['setup']['cfg']['course']['seed']
    passed=set();removed=set();represented=set()
    for j,part in enumerate(q['imports']):
        source=part['alignment']['chosen']['source']
        same,other=('symbolic','long') if source>=2 else ('long','symbolic')
        a=p[same];b=p[other];i=a['cuts'][j];o=b['cuts'][j];r=i['removed']
        assert r==o['removed']
        loss=a['full']['refs']-i['cut']['refs']
        harmless=b['full']['picks']==o['cut']['picks']
        represented.add(same)
        if r:removed.add(same)
        if loss>0 and harmless:passed.add(same)
        edges.append((seed,j+1,source,same,r,a['full']['refs'],i['cut']['refs'],loss,harmless,b['full']['refs'],o['cut']['refs']))
    summary['seeds']+=1;summary['both_sources']+=len(represented)==2;summary['both_removable']+=len(removed)==2;summary['selective_both']+=len(passed)==2
    for k in ['symbolic','long']:summary[k+'_selective']+=k in passed
    summary['long_extra_identical_to_long']+=p['long']['full']['picks']==p['extra']['full']['picks']
    summary['all_shams']+=p['long']['full']['picks']==p['sham']['full']['picks']
write(d,'removals','seed rank source domain copies intended_full intended_cut loss other_identical other_full other_cut'.split(),edges)
write(d,'selectivity',['what','count'],sorted(summary.items()))
for m,y in records('locate','repairs'):
    if y['condition'] in ['double','clean']:continue
    g=next(s for s in y['results'] if s['regime']=='larger')
    # The fixture's oracle is the ground-truth executor, not the site-oracle arm.
    truth=g['oracle']['picks']
    for a in g['arms']:
        name=a['arm'];p=a['score']['picks'];t=nonzero[name,]
        t['overall']+=a['score']['refs'];t['total']+=len(truth)
        assert sum(u==v for u,v in zip(truth,p,strict=True))==a['score']['refs']
        t['defined']+=sum(bool(u) for u in truth)
        t['found']+=sum(int(u!=0 and u==v) for u,v in zip(truth,p,strict=True))
        clusters[y['seed']][name]+=a['score']['refs'];clusters[y['seed']]['n_'+name]+=len(truth)
summarize(d,'defined',['arm'],nonzero)
pairs=defaultdict(list)
for s,z in clusters.items():
    assert z['n_joint']==240
    for k in ['cost','random','reuse','all','oracle','twice']:
        delta(pairs,('joint',),k,(z['joint']-z[k])/240)
paired(d,'clustered',['policy','versus'],pairs)
loss=defaultdict(Counter)
for m,y in records('stress','challenge'):
    scores={a['name']:a['scores'] for a in y}
    for i,f in enumerate(m['fits']):
        if f['run']['arm']!='bank':continue
        ref=scores['plain'][i];a=f['varied']
        for k in ['one','seven','mark','both']:
            test=scores[k][i]
            z=loss[a,k];z['seeds']+=1;z['lower']+=test['refs']<ref['refs'];z['same_score']+=test['refs']==ref['refs']
            z['stable']+=test['picks']==ref['picks'];z['unchanged']+=sum(x==y for x,y in zip(test['picks'],ref['picks'],strict=True))
summarize(d,'stability',['varied','regime'],loss)
