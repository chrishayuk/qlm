from tab import *
r,d=setup()
out=defaultdict(Counter);models=defaultdict(Counter);terms=Counter()
for m,t in stream(r,'unlabelled'):
 s=m['s'];cases={x['name']:x for x in t['results']}
 for i,a in enumerate(m['trials']):
    f=a['fit'];key=s['depth'],a['arm'];u=models[key]
    u['n']+=1;u['fit']+=int(f['solution'] is not None);u['halt_'+f['halt']]+=1;u.update({k:f[k] for k in ['us','trials','checks','states']})
    u['raw_nodes']+=m['nodes'];u['derive_us']+=m['derivation_us']
    u['maps']+=len(a['groups']);u['syntax']+=sum(map(len,a['groups']));u['length']+=len(f['first'])
    u['ways']+=f['log'][-1]['matches'] if f['log'] else 0
    terms.update((a['arm'],x) for x in t['arms'][i])
    for name,x in cases.items():
        v=out[key+(name,)];w=x['rows'][i]
        v['total']+=len(x['target'])
        if w:
            v.update(numerics(w['first']))
            for k in ['first','last','alternate']:
                v[k+'_refs']+=w[k]['refs']
                v[k+'_different']+=sum(a0!=b0 for a0,b0 in zip(w['first']['picks'],w[k]['picks']))
            if name in ('redirect','sham'):
                clean=cases['clean'];p=clean['rows'][i]['first']['picks']
                v['pair']+=sum(a0==y and b0==z for a0,b0,y,z in zip(p,w['first']['picks'],clean['target'],x['target']))
                v['moves']+=sum(a0!=b0 for a0,b0 in zip(p,w['first']['picks']))
                assert all((a0==b0)==(name=='sham') for a0,b0 in zip(clean['target'],x['target']))
            for deleted in w['without']:
                if deleted:
                    v['ablated']+=deleted['refs'];v['ablated_n']+=len(x['target'])
summarize(d,'scores',['depth','arm','test'],out)
summarize(d,'models',['depth','arm'],models)
write(d,'vocabulary',['arm','formula','uses'],[(*k,v)for k,v in sorted(terms.items())])
