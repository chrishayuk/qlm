from tab import *
r,d=setup()
def operators(t):
 c=Counter()
 for k in t:
    if 'Cond' in k:
        c['if']+=1;c.update(operators(k['Cond'][1]));c.update(operators(k['Cond'][2]))
    elif 'Iter' in k:c['repeat']+=1
    else:c['moves']+=1
 return c
models=defaultdict(Counter);scores=defaultdict(Counter);paths=[];pairs=defaultdict(list)
for m,t in stream(r,'tape'):
 s=m['s']['course'];style=s['style'];seed=s['seed']
 for j,x in enumerate(m['models']):
    arm=x['arm'];ops=operators(x['code']);key=style,arm
    for i,h in enumerate(x['log']):
        z=models[*key,i+1];z.update(numerics(h));z['episodes']+=1;z['commits']+=bool(h['proposed'])
        z['perfect']+=h['after']==h['n']
        if i+1==len(x['log']):z.update(ops);z['conditional_loop']+=ops['repeat']>0 and ops['if']>0
    paths.append([style,seed,arm,json.dumps(x['code'])])
    for y in t['scores']:
        for i,q in enumerate(y['panels'][j]):
            v=scores[*key,y['name'],i+1];v.update(numerics(q));v['n']+=s['tests'];v['perfect']+=q['refs']==s['tests']
        delta(pairs,(style,y['name']),arm,(y['panels'][0][-1]['refs']-y['panels'][j][-1]['refs'])/s['tests'])
summarize(d,'models',['population','arm','revision'],models);summarize(d,'scores',['population','arm','test','revision'],scores)
paired(d,'paired',['population','test','comparator'],pairs)
write(d,'programs',['population','seed','arm','model'],paths)
