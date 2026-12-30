from tab import *
r,d=setup()
stats=defaultdict(Counter);src=defaultdict(Counter);pairs=defaultdict(list)
for m,t in stream(r,'return'):
 s=m['s']
 for j,(history,evals) in enumerate(zip(m['source'],t['source'],strict=True)):
    z=src[j,]
    for e,g in zip(history,evals,strict=True):
        z['jobs']+=1;z['us']+=e['elapsed_us'];z['nodes']+=e['nodes'];z['worlds']+=s['tests']
        if g:z['fits']+=1;z['refs']+=g['refs']
 for j,(group,row) in enumerate(zip(m['tasks'],t['tasks'],strict=True)):
    kind=['hard','mixed'][j];out={}
    for a,y in zip(group,row,strict=True):
        arm=a['trial']['arm'];z=stats[kind,arm]
        z['episodes']+=1;z['total']+=s['tests'];z['us']+=a['elapsed_us'];z['nodes']+=a['nodes'];z['probes']+=len(a['probes'])
        z['trials']+=a['trial']['fit']['trials'];z['halt_'+a['trial']['fit']['halt']]+=1
        z['touch']+=y['touch'];out[arm]=0
        if y['test']:
            z['fit']+=1;z['reopened']+=not row[0]['test']
            z['refs']+=y['test']['refs'];out[arm]=y['test']['refs']
            z['alt']+=y['counter']['refs'];z['train']+=y['train']['refs']
            z['moved']+=sum(u!=v for u,v in zip(y['test']['picks'],y['counter']['picks']))
    for arm,v in out.items():
        if arm!='bank':delta(pairs,(kind,),arm,(out['bank']-v)/s['tests'])
summarize(d,'scores',['task','arm'],stats)
summarize(d,'sources',['flipped'],src)
paired(d,'paired',['task','against'],pairs)
