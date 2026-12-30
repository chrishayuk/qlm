from tab import *
r,d=setup()
out=defaultdict(Counter);models=defaultdict(Counter);examples=[];pairs=defaultdict(list)
for m,t in stream(r,'stories'):
 s=m['s'];style=s['style'];seed=s['seed'];arms=dict(m['fits'])
 for arm,f in arms.items():
    z=models[style,arm];z['fits']+=1;z.update(numerics(f));z['rules']+=len(f['rules'])
 for x in t['examples']:examples.append([style,seed,*x.values()])
 ref={x['name']:x for x in t['regimes']}['fresh']
 for x in t['regimes']:
    key=style,x['name'];z=out[key];z['n']+=s['tests'];z.update(x['base'])
    z['random']+=x['random']
    for j,(arm,g)in enumerate(zip(arms,x['scores'])):
        z[arm]+=g['exact'];z[arm+'_refs']+=g['refs']
        if j==0:
            z.update({a:g[a] for a in ['nodes','edges','local','null','us'] if a!='local'})
            z['reads']+=g['local']
            if x['name'] in ['switch','payload','sham','unlink','reverse']:
                old=ref['scores'][j]
                z['word_changed']+=sum(a!=b for a,b in zip(g['words'],old['words']))
                z['pos_changed']+=sum(a!=b for a,b in zip(g['picks'],old['picks']))
                z['both']+=sum(a==b and c==d0 for a,b,c,d0 in zip(g['picks'],x['indices'],old['picks'],ref['indices']))
            for name,baseline in x['base'].items():delta(pairs,key,name,(g['exact']-baseline)/s['tests'])
    z['single']+=x['single']['exact'];z['joint']+=(x['joint'] or {}).get('hits',0)
    z['joint_fit']+=bool(x['joint'])
summarize(d,'scores',['population','test'],out)
summarize(d,'models',['population','arm'],models)
write(d,'examples',['population','seed',*t['examples'][0].keys()],examples)
paired(d,'paired',['population','test','other'],pairs)
