"""Paired evaluation, component and cost controls. No outputs are used by acquisition."""
from pathlib import Path
import json,math,sys,random,collections
root=Path(sys.argv[1]); rng=random.Random(17913)
def read(p):return json.loads(p.read_text())
# Resample whole original documents within book. Summaries conditional on these texts.
for kind in ['char','word','synthetic']:
    cases=sorted(d for d in (root/'main').iterdir() if d.name.endswith(kind) or (kind=='synthetic' and d.name.isdigit()))
    for a,b in ([('single','sparse'),('teacher','sparse')] if kind=='synthetic' else [('memory','soft'),('memory','sparse'),('hard','memory')]):
        groups=[]
        for d in cases:
            docs=read(d/'source/test.json')
            g=[];scores=iter(read(d/'test/scores.json')['scores'])
            oracle=iter(read(d/'source/truth.json')['probs']) if a=='teacher' else None
            for doc in docs:
                n=1 if kind=='synthetic' else len(doc)
                delta=0
                for _ in range(n):
                    y,m=next(scores)
                    pa=next(oracle)[y] if oracle else m[a][0]
                    delta+=math.log2(m[b][0]/pa)
                g.append((delta,n))
            assert next(scores,None) is None
            groups.append(g)
        def diff(z):return sum(v for v,k in z)/sum(k for v,k in z)
        draws=sorted(diff([e for g in groups for e in rng.choices(g,k=len(g))]) for _ in range(2000))
        print(kind,a,b,round(diff(sum(groups,[])),6),round(draws[49],6),round(draws[1949],6),[round(diff(g),6)for g in groups])
for kind in ['recent','wide']:
    for p in sorted((root/kind).glob('*/test.json')):
        if p.parent.name=='parity':continue
        r=read(p)
        n=512 if p.parent.name.endswith('512')else 64 if p.parent.name.endswith('char')else 128
        for k in ['grow','swapped']:
            print(kind,p.parent.name,k,'to recent, savings named and other',*[round(sum(math.log2(x['recent'][0]/x[k][0])for y,x in r if (y<n)==b),3)for b in [True,False]])
total=collections.Counter()
for p in sorted((root/'diagnostics').glob('*[a-z].json')):
    data=read(p)['held']
    for i in [0,1]:
        total['end'+str(i)]+=data['ends'][i];total['hit'+str(i)]+=data['named_hits'][i]
        total['loss'+str(i)]+=data['loss'][i]
        for j in range(3):total[str(j)]+=data['categories'][i][j]*(1 if i else -1)
print('cost',total)
