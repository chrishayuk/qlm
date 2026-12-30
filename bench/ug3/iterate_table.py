from tab import *
r,d=setup()
models=defaultdict(Counter);out=defaultdict(Counter);edits=[];pairs=defaultdict(list)
arms=['initial']+[a+str(i) for a in ['progress','reverse','joint','finite'] for i in range(2)]
for m,t in stream(r,'length'):
 s=m['s']['course'];seed=s['seed']
 for name,history in m['runs'].items():
    for j,x in enumerate(history):
        key=name+str(j);u=models[key,];z=x['stats'];u.update(numerics(z))
        u['tasks']+=1;u['loops']+=len(x['program']['acquired']);u['committed']+=z['site'] is not None
        u['checked']+=x['checked'];u['perfect']+=x['checked']==z['labels']
        edits.append([seed,key,json.dumps(z['site']),json.dumps(x['program']['acquired']),z['before'],z['after'],z['labels']])
 for test in t['regimes']:
    name=test['name']
    for key in arms:
        z=out[name,key];z['n']+=s['tests'];g=test['scores'].get(key)
        if g:
            z.update(numerics(g))
            for x in g['interventions']:
                z.update({x['mode']+'_'+a:b for a,b in numerics(x).items()})
            z['originally_correct']+=test['scores']['initial']['refs']
            z['harmed']+=sum(u==v and w!=v for u,w,v in zip(test['scores']['initial']['endpoint'],g['endpoint'],test['answers']))
            z['rescued']+=sum(u!=v and w==v for u,w,v in zip(test['scores']['initial']['endpoint'],g['endpoint'],test['answers']))
        if key!='progress1':delta(pairs,(name,),key,(test['scores'].get('progress1',{}).get('refs',0)-(g or {}).get('refs',0))/s['tests'])
summarize(d,'scores',['regime','arm'],out);summarize(d,'models',['arm'],models)
write(d,'edits',['seed','arm','patch','iterations','before','after','labels'],edits)
paired(d,'paired',['regime','comparator'],pairs)
