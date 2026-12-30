from tab import *
r,d=setup()
out=defaultdict(Counter);sources=Counter();causal=defaultdict(Counter)
for m,t in stream(r,'twins'):
 s=m['s'];pred={}
 for f,y in zip(m['bank'],t['sources'],strict=True):
    sources['n']+=1;sources['total']+=s['tests'];sources['us']+=f['us'];sources['trials']+=f['trials']
    if y:sources['correct']+=y['test']['refs'];sources['exact']+=y['same']
 for x,y in zip(m['trials'],t['results'],strict=True):
    key=x['flank'],x['extra'];arm=x['arm'];pred[*key,arm]=y['predictions']
    z=out[*key,arm]
    z['tied']+=y['tied'];z['pairs']+=1;z['discord']+=y['discord']*2
    for f,h in zip(x['models'],y['pair'],strict=True):
        z.update({k:f[k] for k in ['us','prep_us','states','trials','checks']})
        z['total']+=s['tests'];z['halt_'+f['halt']]+=1
        z['words']+=len(f['first']);z['ways']+=f['log'][-1]['matches'] if f['log'] else 0
        if h:
            z['fit']+=1;z.update({k:h[k] for k in ['right','wrong','same','correct']})
            z['hits']+=h['test']['refs'];z['run_us']+=h['test']['us'];z['train']+=h['train']['hits']
 for flank in [False,True]:
    for extra in s['extra']:
        for a,b in [('mixed','reverse'),('matched','swapped'),('mixed','corrupt'),('mixed','absent')]:
            z=causal[flank,extra,a,b]
            for group0,group1 in zip(pred[flank,extra,a],pred[flank,extra,b]):
                for u,v in zip(group0,group1):
                    z['n']+=1;z['changed']+=u!=v;z['both_defined']+=u*v>0
                    z['changed_defined']+=u!=v and u*v>0
summarize(d,'scores',['flank','extra','bank'],out)
summarize(d,'controls',['flank','extra','a','b'],causal)
summarize(d,'sources',['bank'],{('all',):sources})
