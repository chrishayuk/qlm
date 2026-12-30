from tab import *
r,d=setup();scores=defaultdict(Counter);ablate=defaultdict(Counter);pairs=defaultdict(list);cost=defaultdict(Counter)
for m,t in stream(r,'fuse'):
 n=m['cfg']['setup']['cfg']['course']['tests'];reg={}
 for a in m['rounds']:
    z=cost[a['arm'],];h=a['log'];z['fits']+=h[-1]['after']==h[-1]['n'];z['total']+=h[-1]['n'];z['train']+=h[-1]['after'];z['calls']+=sum(i['alignment']['calls'] for i in a['imports']);z['us']+=a['us'];z['size']+=h[-1]['size'];z['candidates']+=sum(v['candidates'] for v in h);z['edits']+=sum(v['proposed']!=None for v in h);z['checks']+=sum(v['checks'] for v in h);z['caps']+=sum(v['halted'] for v in h)
 for panel in t:
    k=panel['regime']
    for a,e in zip(m['rounds'],panel['trials'],strict=True):
        arm=a['arm'];w=e['full'];z=scores[k,arm];z['n']+=n;z['episodes']+=1;z['refs']+=w['refs'];z['hits']+=w['hits'];z['perfect']+=w['refs']==n;z['us']+=w['us'];z['nodes']+=w['nodes']
        reg[k,arm]=w
        z['any_cut']+=any(v['cut']['refs']!=w['refs'] for v in e['cuts'])
        for j,(v,u) in enumerate(zip(e['cuts'],a['imports'],strict=True)):
            h=ablate[k,arm,j+1];h['episodes']+=1;h['total']+=n;h['full']+=w['refs'];h['alone']+=v['alone']['refs'];h['cut']+=v['cut']['refs'];h['matches']+=v['removed'];h['symbolic']+=u['alignment']['chosen']['source']>=2;h['cut_changed']+=v['cut']['picks']!=w['picks']
            if not v['removed']:assert v['cut']['picks']==w['picks']
    for arm in ['empty','shuffle']:delta(pairs,(k,),arm,(reg[k,'bank']['refs']-reg[k,arm]['refs'])/n)
 for arm in ['bank','shuffle','empty']:
    assert reg['sham',arm]['picks']==reg['long',arm]['picks']
    z=scores['both',arm];z['n']+=2*n;z['episodes']+=1;z['perfect']+=all(reg[k,arm]['refs']==n for k in ('long','symbolic'))
    for k in ['long','symbolic']:
        for q in ['hits','refs']:z[q]+=reg[k,arm][q]
 for arm in ['empty','shuffle']:delta(pairs,('both',),arm,sum(reg[k,'bank']['refs']-reg[k,arm]['refs'] for k in ['long','symbolic'])/(2*n))
summarize(d,'scores',['regime','arm'],scores)
summarize(d,'cuts',['regime','arm','rank'],ablate)
summarize(d,'cost',['arm'],cost)
paired(d,'paired',['regime','against'],pairs)
