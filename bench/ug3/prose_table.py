from tab import *
r,d=setup()
rows=defaultdict(Counter);learn=defaultdict(Counter);lex=[]
for m,t in stream(r,'words'):
 s=m['s'];arm=s['arm'];n=s['sample']['n'];fit=m['fit']
 z=learn[n,arm];z.update(numerics(fit));z['rules']+=len(fit['rules']);z['readouts']+=sum('Read' in a['action'] for a in fit['rules'])
 z['load_us']=m['load_us']
 for j,rule in enumerate(fit['rules']):
    g=rule['guard'];a=rule['action'];vocab=m['lex']['words']
    if 'Is' in g:g['Is'][1]=vocab[g['Is'][1]-1]
    if 'Word' in a:a['Word']=vocab[a['Word']-1]
    lex.append((n,arm,j,json.dumps(g),json.dumps(a),rule['support'],rule['changes'],rule['gain']))
 for x in t['results']:
    v=rows[n,arm,x['book']];v.update(numerics(x));v.update(numerics(x['original']));v['without']=x['cut']['hits']
    v.update({('base_'+k):val for k,val in x['baselines'].items()})
    assert v['hits']-v['without']==v['gained_by_equal']-v['lost_by_equal']
    assert len(x['target'])==v['n']
summarize(d,'scores',['labels','arm','book'],rows)
summarize(d,'models',['labels','arm'],learn)
write(d,'clauses',['labels','arm','index','condition','action','support','applies','gain'],lex)
