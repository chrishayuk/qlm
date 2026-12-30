from tab import *
r,d=setup()
out=defaultdict(Counter);models=defaultdict(Counter)
for m,t in stream(r,'incidence'):
 s=m['spec'];z={x['which']:x for x in t['results']}
 for i,a in enumerate(m['fits']):
    f=a['fit'];case=s['depth'],a['layout'],a['menu'];u=models[case]
    u['count']+=1;u['cov']+=bool(f['solution']);u['halt_'+f['halt']]+=1
    u['ways']+=f['log'][-1]['matches'] if f['log'] else 0
    u['position_uses']+=sum('Rank' in o for o in a['arm']);u['lenses']+=len(a['arm'])
    u['refs']+=(t['train'][i] or {}).get('refs',0);u['labels']+=s['labels']
    u.update({k:f[k] for k in ['us','states','trials','checks','prep_us']})
    for name,x in z.items():
        v=out[case+(name,)];v['total']+=s['tests']
        g=x['grades'][i]
        if g:
            v.update({k:g[k] for k in ['n','hits','refs','null','us','nodes']})
            ref=z[dict(equal_redirect='equal',twin_b='twin_a').get(name,'shuffle') if name in ('sham','redirect','equal','equal_redirect','twin_b') else name]
            before=ref['grades'][i]['picks']
            v['changed']+=sum(a0!=b0 for a0,b0 in zip(before,g['picks']))
            v['pair']+=sum(a0==c and b0==d0 for a0,b0,c,d0 in zip(before,g['picks'],ref['target'],x['target']))
    assert z['twin_a']['target']!=z['twin_b']['target']
    for name in ['redirect','equal_redirect','twin_b']:
        assert all(a0!=b0 for a0,b0 in zip(z['twin_a' if name=='twin_b' else 'shuffle']['target'],z[name]['target']))
    assert z['shuffle']['target']==z['sham']['target']
    if f['solution']:assert z['twin_a']['grades'][i]['picks']==z['twin_b']['grades'][i]['picks']
cols=['depth','training','menu']
summarize(d,'scores',cols+['test'],out)
summarize(d,'models',cols,models)
