from tab import *
r,d=setup()
stats=defaultdict(Counter);sources=defaultdict(Counter);pairs=defaultdict(list)
for m,t in stream(r,'recode'):
 cfg=m['cfg'];s=cfg['course'];n=s['tests'];tmp={}
 for i,h in enumerate(m['school']['log']):
    z=sources['time' if i<6 else 'symbolic',1+i%6];z.update(numerics(h));z['jobs']+=1
 for a,y in zip(m['trials'],t['results'],strict=True):
    k=a['kind'],a['n'],a['arm'];z=stats[k];z['total']+=n;z['episodes']+=1;f=a['fit'];z.update(numerics(f))
    if y:
        v=f['winner'];z['fit']+=1;z['right_domain']+=int((v['source']>=2)==(k[0]=='symbolic'))
        z['source_'+str(v['source'])]+=1;z['exact_axes']+=y['recovered'];z['lexical']+=len(v['words'])
        z['refs']+=y['eval']['refs'];z['hits']+=y['eval']['hits'];z['without_words']+=y['unbound']['refs'];z['identity_axes']+=y['unrotated']['refs'];z['train']+=y['fit']['hits']
        z['perfect']+=y['eval']['refs']==n;z['exec_us']+=y['eval']['us']
    tmp[k]=y['eval']['refs'] if y else 0
 for c,y in zip(m['cold'],t['cold'],strict=True):
    k=c['kind'],max(cfg['prefix']),'cold';z=stats[k];z['total']+=n;z['episodes']+=1;z['refs']+=y['refs'];z['hits']+=y['hits']
    z['perfect']+=y['refs']==n;z['train']+=c['log'][-1]['after'];z['fit']+=c['log'][-1]['after']==k[1]
    z['us']+=sum(h['us'] for h in c['log']);z['exec_us']+=y['us']
    tmp[k]=y['refs']
 for (kind,count,name),v in tmp.items():
    if name!='blind':delta(pairs,(kind,count),name,(tmp[kind,count,'blind']-v)/n)
summarize(d,'scores',['kind','labels','arm'],stats)
summarize(d,'acquisition',['population','revision'],sources)
paired(d,'paired',['kind','labels','against'],pairs)
