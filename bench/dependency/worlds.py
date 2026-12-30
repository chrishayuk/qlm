"""Fixture generation only. Inputs to fit are prefix IDs and one answer."""
import random,sys,json
from pathlib import Path
from collections import Counter
root=Path(sys.argv[1]);stage=sys.argv[2]
seeds=[17,113,821] if stage!='dev' else [37]
def equal(x,y):
    assert len(x)==len(y) and x[-8:]==y[-8:] and x!=y
    for d in range(1,10):
        assert Counter(zip(*(x[i:] for i in range(d))))==Counter(zip(*(y[i:] for i in range(d))))
    for d in range(1,9):assert Counter(zip(x,x[d:]))==Counter(zip(y,y[d:]))
    for v in set(x):
        assert x.index(v)==y.index(v) and x[::-1].index(v)==y[::-1].index(v)
def pair(r,kind,test):
    k,j,m,n,u,v,w,z,f,g,h,i,p,q,l,t=r.sample(range(32,64) if test else range(32),16)
    old=kind=='old'
    variable=kind in ('variable','paraphrase','suffix')
    chain=kind in ('chain','stale','reversechain')
    rev=kind=='reverse'
    second=kind=='second'
    def event(key,val):
        if rev:return [val,g,key]
        if variable:
            x=[key]+[r.choice([g,h,i])for _ in range(r.randint(5,10) if test else r.randint(1,4))]+[val]
            if kind=='paraphrase':x[:0]=[l,t]
            return x+([t]if kind=='suffix'else [])
        return [key,g,h,val] if chain or second else [key,g,val]
    a,b=event(m if chain else k,u),event(m if chain else k,v)
    if variable:b=[v if x==u else x for x in a]
    blocks=[a,b]
    d=event(n if chain else j,w)
    blocks.insert(r.randrange(3),d)
    if chain:
        blocks.insert(0 if kind!='reversechain' else len(blocks),[k,i,m])
        if kind=='stale':blocks.insert(1,[k,i,n])
    if kind=='alias':blocks.append(event(j,r.choice([u,v])))
    # End markers, identical padding across swappable boundaries. The prefix and
    # suffix repeat the possible values to defeat first and last mention.
    seq=[u,v,w,z,g,h,i,f,l,t,65]
    tail=[f]*8+[z,w,v,u,65,p,q,k]
    pad=[f]*8
    result=[]
    for swap in [False,True]:
        x=seq[:];pos={}
        for block in blocks:
            actual=(b if block is a else a) if swap and (block is a or block is b) else block
            x+=pad
            if actual is a or actual is b:
                pos[0 if actual is a else 1]=len(x)+actual.index(m if chain else k)
            if actual is d:pos[2]=len(x)
            x+=actual+[65]
        x+=tail
        latest=int(not swap); correct=1-latest if old else latest
        if kind=='stale':y=w
        else:y=[u,v][correct]
        assert len(x)<=128
        result.append([x,y,pos[correct],pos[1-correct],pos[2],[v,u][correct]])
    equal(result[0][0],result[1][0])
    return result
for seed in seeds:
    for kind in (['current','old','variable','second','chain'] if stage=='fit' else ['current','old','variable','second','chain','stale','reverse','alias','paraphrase','suffix','reversechain']):
        r=random.Random(seed*100+['dev','fit','final'].index(stage))
        count={'dev':3,'fit':8,'final':32}[stage]
        pairs=[pair(r,kind,stage!='fit') for _ in range(count)]
        if stage=='fit':pairs=[row[:2]for pair_ in pairs for row in pair_]
        (root/f'{stage}-{seed}-{kind}.json').write_text(json.dumps(pairs))
