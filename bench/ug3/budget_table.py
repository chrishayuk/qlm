from tab import *
r,d=setup();scores=defaultdict(Counter);pairs=defaultdict(list);by=defaultdict(dict);checks={};imp={}
from verify_bundle import normal
for m,t in stream(r,'allowance'):
 cfg=m['cfg'];s=cfg['setup'];n=s['cfg']['course']['tests'];seed=s['cfg']['course']['seed']
 stamp=normal(m['school']),[panel['target'] for panel in t]
 assert checks.setdefault(seed,stamp)==stamp
 for ix,a in enumerate(m['rounds']):
    k=(s['rounds'],cfg['max_imports'] if a['arm']=='bank' else 0);z=scores[k];h=a['log'];z['fits']+=h[-1]['after']==h[-1]['n'];z['labels']+=h[-1]['n'];z['train']+=h[-1]['after'];z['us']+=a['us'];z['size']+=h[-1]['size'];z['candidates']+=sum(v['candidates'] for v in h);z['edits']+=sum(v['proposed']!=None for v in h);z['checks']+=sum(v['checks'] for v in h);z['caps']+=sum(v['halted'] for v in h)
    z['prior_us']+=sum(x['us'] for x in m['school']['log']) if k[1] else 0
    for j,x in enumerate(a['imports']):
        z['align_us']+=x['alignment']['us']
        assert imp.setdefault((seed,j),normal(x))==normal(x)
    panels={y['regime']:y['trials'][ix]['full'] for y in t}
    assert panels['sham']['picks']==panels['long']['picks']
    z['n']+=n
    tot=panels['long']['refs']+panels['symbolic']['refs']
    assert k not in by[seed]
    by[seed][k]=tot/(2*n)
    z['both']+=tot;z['perfect']+=int(tot==2*n)
    for panel,v in panels.items():
        z[panel]+=v['refs']
for s,v in by.items():
    assert len(v)==8
    for k,w in v.items():delta(pairs,k,'six_with_four',v[(6,4)]-w)
summarize(d,'scores',['passes','imports'],scores)
paired(d,'paired',['passes','imports','reference_minus_row'],pairs)
write(d,'seeds',['seed','passes','imports','score'],[(s,*k,w) for s,v in by.items() for k,w in v.items()])
