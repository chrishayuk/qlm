from tab import *
r,d=setup()
result=defaultdict(Counter);work=defaultdict(Counter);diff=defaultdict(list)
for m,e in stream(r,'repairs'):
    cond=e['condition']
    g=m['fits']['all'][1][0]
    for label in [cond]+(['single'] if cond not in ['double','clean'] else []):
        for pool in (['all','signalled'] if g['initial'] else ['all','silent']):
            for name,(expr,z) in m['fits'].items():
                f=z[-1];h=z[0];v=work[label,pool,name]
                for row in z:
                    v.update({k:l for k,l in numerics(row).items() if k not in ['first_exact','best_site','initial','left']})
                v.update(worlds=1,errors=h['initial'],loss=f['left'],fit=(f['left']==0),same=(expr==e['truth']),changed=(expr!=m['old']),unique=(len(g['sites'])==1),holding=len(g['sites']),screen=len(h['plausible']),local=h['best_site'] in e['faults'],possible=all(i in h['plausible'] for i in e['faults']),raw=m['spec']['n'])
            for s in e['results']:
                ref=next(t['score']['refs'] for t in s['arms'] if t['arm']=='joint')
                for z in s['arms']:
                    v=result[label,pool,s['regime'],z['arm']]
                    t=z['score']
                    v.update(numerics(t))
                    v.update(base=s['base']['refs'],old_hits=s['base']['hits'],worlds=1,perfect=t['refs']==t['n'],rescued=z['rescued'],harmed=z['harmed'])
                    delta(diff,(label,pool,s['regime']),z['arm'],(ref-t['refs'])/t['n'])
summarize(d,'work',['fault','group','arm'],work)
summarize(d,'scores',['fault','group','regime','arm'],result)
paired(d,'paired',['fault','group','regime','versus'],diff)
