from tab import *
r,d=setup();scores=defaultdict(Counter);pairs=defaultdict(list);work=defaultdict(Counter)
for m,t in stream(r,'challenge'):
 n=m['cfg']['setup']['cfg']['course']['tests'];reg={}
 for f in m['fits']:
    u=f['run'];z=work[f['varied'],u['arm']];z['us']+=u['us'];z['train']+=u['log'][-1]['after'];z['labels']+=u['log'][-1]['n'];z['checks']+=sum(x['checks'] for x in u['log']);z['calls']+=sum(x['alignment']['calls'] for x in u['imports']);z['size']+=u['log'][-1]['size'];z['edits']+=sum(x['proposed']!=None for x in u['log'])
 for y in t:
    k=y['name']
    for f,v in zip(m['fits'],y['scores'],strict=True):
        a=f['run']['arm'];var=f['varied'];z=scores[var,k,a];z['n']+=n;z['perfect']+=v['refs']==n;z['refs']+=v['refs'];z['hits']+=v['hits'];z['nodes']+=v['nodes'];z['exec_us']+=v['us'];reg[var,k,a]=v['refs']
    for a in m['cfg']['arms']:
        delta(pairs,(k,a),'varied_minus_fixed',(reg[True,k,a]-reg[False,k,a])/n)
    for mode in [False,True]:
        for a in ['empty','damaged']:delta(pairs,(k,a),'bank_minus_arm_'+str(mode),(reg[mode,k,'bank']-reg[mode,k,a])/n)
 for a in m['cfg']['arms']:
    for k in ['one','seven','mark','both']:
        gap=lambda h:reg[h,k,a]-reg[h,'plain',a]
        delta(pairs,(k,a),'interaction',(gap(True)-gap(False))/n)
summarize(d,'scores',['varied','regime','arm'],scores)
summarize(d,'cost',['varied','arm'],work)
paired(d,'paired',['regime','arm','contrast'],pairs)
