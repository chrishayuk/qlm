from tab import *
r,d=setup()
stats=defaultdict(Counter);pairs=defaultdict(list)
for m,t in stream(r,'adapt'):
 cfg=m['plan']['cfg'];n=cfg['course']['tests'];l=cfg['prefix'][-1]
 for j,y in zip(m['jobs'],t,strict=True):
    kind=j['kind'];scores={}
    for arm in ['exact','blind','start','history','cold','choose']:
        z=stats[kind,arm];z['total']+=n;z['episodes']+=1;z['ntrain']+=l
        a=arm if arm!='choose' else ('history' if j['choose_history'] else 'cold')
        v=y[a];scores[arm]=0
        if arm=='choose':z['from_history']+=j['choose_history']
        if a in ('blind','start','history'):
            h=j['blind' if a=='blind' else 'guess'];z['axes']+=int(y['axes']==h['chosen']['axes'])
            z['in_domain']+=int((kind in ('symbolic','drift'))==(h['chosen']['source']>=2))
        if arm in ('history','start','blind','choose','exact'):
            h=j[{'blind':'blind','exact':'exact'}.get(arm,'guess')]
            z['calls']+=h['calls'];z['traversals']+=h['traversals'];z['align_us']+=h['us'];z['us']+=h['us']
        for step in (['history','cold'] if arm=='choose' else [arm] if arm in ('history','cold') else []):
            log=j[step]['log']
            z['edits']+=sum(x['proposed']!=None for x in log);z['checks']+=sum(x['checks'] for x in log);z['us']+=sum(x['us'] for x in log)
            z['caps']+=sum(x['halted'] for x in log)
        if y.get('old') and a in y['old']:z['return_refs']+=y['old'][a]['refs']
        if not v:continue
        fit=l if a=='exact' else (j[a]['log'][-1]['after'] if a in ('history','cold') else h['hits'])
        z['train']+=fit;z['fits']+=int(fit==l)
        z['exec_us']+=v['us'];z['nodes']+=v['nodes'];z['hits']+=v['hits'];z['refs']+=v['refs'];z['perfect']+=int(v['refs']==n)
        scores[arm]=v['refs']
    for arm in ['exact','cold','blind','start','choose']:delta(pairs,(kind,),arm,(scores['history']-scores[arm])/n)
summarize(d,'scores',['kind','arm'],stats)
paired(d,'paired',['kind','against'],pairs)
