from tab import *
from verify_bundle import normal
r,d=setup();pairs=defaultdict(list);scores=defaultdict(Counter);by=defaultdict(dict);checks={}
for m,t in stream(r,'labels'):
 cfg=m['cfg']['setup']['cfg'];seed=cfg['course']['seed'];n=cfg['prefix'][0]
 stamp=normal(m['school']),[panel['target'][-72:] for panel in t]
 assert checks.setdefault(seed,stamp)==stamp
 for ix,a in enumerate(m['rounds']):
    arm=a['arm'];z=scores[n,arm];h=a['log'];z['fits']+=h[-1]['after']==2*n;z['labels']+=h[-1]['n'];z['train']+=h[-1]['after'];z['us']+=a['us'];z['size']+=h[-1]['size'];z['candidates']+=sum(v['candidates'] for v in h);z['edits']+=sum(v['proposed']!=None for v in h);z['checks']+=sum(v['checks'] for v in h);z['caps']+=sum(v['halted'] for v in h)
    z['prior_us']+=sum(x['us'] for x in m['school']['log']) if arm=='bank' else 0
    val={}
    for y in t:
        v=y['trials'][ix]['full'];assert len(y['target'])==120-n
        flags=[u==w for u,w in zip(v['picks'],y['target'],strict=True)]
        assert sum(flags)==v['refs']
        k=y['regime'];val[k]=sum(flags[-72:]);z[k]+=val[k]
    assert val['sham']==val['long']
    z['n']+=72;total=val['long']+val['symbolic'];z['both']+=total;z['perfect']+=total==144
    assert (n,arm) not in by[seed]
    by[seed][n,arm]=total/144
for seed,v in by.items():
    assert len(v)==12
    for n in (2,4,8,16,24,48):
        for j in sorted({n,48}):
            delta(pairs,(n,),j,v[n,'bank']-v[j,'empty'])
summarize(d,'scores',['per_family','arm'],scores)
paired(d,'paired',['bank_n','empty_n'],pairs)
write(d,'seeds',['seed','n','arm','held_fraction'],[(s,*k,w) for s,v in by.items() for k,w in v.items()])
