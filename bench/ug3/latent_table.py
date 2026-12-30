from tab import *
r,d=setup()
out=defaultdict(Counter);models=defaultdict(Counter);pairs=defaultdict(list);examples=[]
for m,t in stream(r,'wires'):
 s=m['s']['course'];style=s['style'];seed=s['seed'];f=m['fit'];m1=models[style,]
 m1.update(numerics(f));m1['tasks']+=1;m1['fit']+=bool(f['first']);m1['shuffled']+=bool(m['shuffled']['first']);m1['noise_cap']+=m['shuffled']['cap']
 m1['flat_us']+=m['flat']['fit_us'];m1['flat_cap']+=m['flat']['clipped']
 for result in t['results']:
    key=style,result['name'];z=out[key];n=len(result['target']);z['n']+=n
    z['flat']+=result['flat']['refs'];z['flat_hits']+=result['flat']['exact']
    g=result['first'];h=result['last']
    if g:
        z.update(numerics(g));z['last']+=h['refs'];z['latent_last']+=h['latent']
        z['boundary_disagree']+=sum(a!=b for a,b in zip(g['middle'],h['middle']))
        z['disagree']+=sum(a!=b for a,b in zip(g['endpoint'],h['endpoint']))
        for a in g['interventions']:
            z.update({a['mode']+'_'+k:v for k,v in numerics(a).items()})
        if key[1]=='fresh':
            examples.append((seed,style,json.dumps(f['first']),result['example'],result['trace'][0][0],g['middle'][0],result['target'][0],g['endpoint'][0]))
    delta(pairs,key,'refs_minus_flat',((g or {}).get('refs',0)-result['flat']['refs'])/n)
summarize(d,'scores',['population','test'],out)
summarize(d,'models',['population'],models)
write(d,'examples',['seed','population','program','input','intended_mid','inferred_mid','target','observed'],examples)
paired(d,'paired',['population','test','metric'],pairs)
