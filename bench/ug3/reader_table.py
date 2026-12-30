from tab import *
r,d=setup()
scores=defaultdict(Counter);cost=defaultdict(Counter);base=defaultdict(Counter);out=[]
for m,t in stream(r,'read'):
 s=m['p']['sample']['start']
 for a in m['paths']:
    frames=a['frames'];z=cost[s,a['arm']];z['us']=a['us'];z['candidate']=a['chosen'];z['cal']=frames[a['chosen']]['calibration'];z['fit']=sum(h['log'][-1]['after'] for h in frames);z['train']=m['p']['sample']['n'];z['edits']=sum(l['proposed'] is not None for h in frames for l in h['log']);z['checks']=sum(l['checks'] for h in frames for l in h['log'])
 for panel in t:
    b=panel['name'];base[s,b].update(panel['base']);base[s,b]['n']=panel['n']
    for a,w in zip(m['paths'],panel['scores'],strict=True):
        z=scores[s,b,a['arm']];z['n']=panel['n'];z.update(numerics(w['full']));z['last']=w['all'][-1];z['sum_blocks']=sum(w['all']);z['k']=len(w['all'])
        for j in ('cut','renamed'):
            z[j]=w[j]['hits'];z[j+'_changes']=sum(x!=y for x,y in zip(w['full']['indices'],w[j]['indices'],strict=True))
        out.append((s,b,a['arm'],*w['all']))
summarize(d,'scores',['start','book','arm'],scores)
summarize(d,'cost',['start','arm'],cost)
summarize(d,'base',['start','book'],base)
write(d,'blocks',['start','book','arm']+list(range(len(out[0])-3)),out)
