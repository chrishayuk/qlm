from tab import *
r,d=setup()
a=defaultdict(Counter);work=defaultdict(Counter);dist=defaultdict(list);patch=Counter()
for m,e in stream(r,'patterns'):
    per=defaultdict(Counter)
    for x in m['bank']:patch[json.dumps(x['action'])]+=1
    work['history',].update(clusters=1,learn_us=m['learn_us'],checks=m['cost'],solved=len(m['bank']),n=m['spec']['history'])
    for t,p in zip(m['targets'],e['panels'],strict=True):
        regime='new' if p['kind']==1 else 'rotated'
        work[regime,].update(numerics(t));work[regime,].update(episodes=1,solvable=t['hits']>0)
        for z in p['rows']:
            for g in (['all','error'] if p['initial'] else ['all','silent']):
                key=(regime,g,z['budget'],z['policy'])
                a[key].update({k:x for k,x in numerics(z).items() if k!='budget'})
                a[key].update(count=1,base=p['prior'],perfect=z['correct']==z['n'])
                per[key].update(correct=z['correct'],n=z['n'])
    for k,v in per.items():
        if k[1]=='all':
            dist[k].append((per[(*k[:-1],'learned')]['correct']-v['correct'])/v['n'])
fields=['regime','pool','budget','policy']
summarize(d,'scores',fields,a);summarize(d,'work',['which'],work);paired(d,'paired',fields,dist)
write(d,'actions',['pattern','count'],patch.most_common())
