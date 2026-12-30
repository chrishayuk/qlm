from tab import *
r,d=setup()
out=defaultdict(Counter);pairs=defaultdict(list)
for m,t in stream(r,'interval'):
 seed=m['cfg']['s']['seed'];tmp=defaultdict(Counter)
 for x,y in zip(m['trials'],t['results'],strict=True):
    key=x['kind'],x['arm'];f=x['outcome'];z=tmp[key];e=y['edit']
    z['tasks']+=1;z['total']+=m['cfg']['s']['tests'];z.update(numerics(f));z['halt_'+f['halt']]+=1
    if x['ordinary']:
        z['ordinary_us']+=x['ordinary']['us'];z['ordinary_trials']+=x['ordinary']['trials']
    z['random_us']+=x['random_us'];z['draws']+=x['draws']
    if e:
        z['before']+=e['old']['refs'];z['before_n']+=e['old']['n'];z['fit']+=1
        z.update({k:e[k] for k in ('base','site','located','minimal')})
        z['changed']+=sum(a!=b for a,b in zip(e['old']['picks'],e['chosen']['test']['picks']))
    for name,score in [('chosen',e and e['chosen']),('ordinary',y['ordinary']),('random',y['random'])]:
        if score:
            z[name+'_exact']+=score['recovered'];z[name+'_hits']+=score['test']['refs'];z[name+'_us']+=score['test']['us'] if name=='chosen' else 0
            z[name+'_train']+=score['train']['hits']
 for key,z in tmp.items():
    out[key].update(z)
    if key[-1]=='all':
        for name in ['ordinary','random']:
            delta(pairs,key,name,(z['chosen_hits']-z[name+'_hits'])/z['total'])
summarize(d,'scores',['kind','bank'],out)
paired(d,'paired',['kind','bank','comparator'],pairs)
