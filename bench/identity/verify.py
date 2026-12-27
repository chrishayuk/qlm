"""Independent outcome-only verification. No output feeds back into learning."""
from pathlib import Path
from collections import Counter
import sys,json,math
b=Path(sys.argv[1])
fit,*books=map(json.loads,(b/'results.jsonl').read_text().splitlines())
assert len(books)==4 and fit==json.loads((b/'training.jsonl').read_text().splitlines()[0])
assert all(abs(math.fsum(row)-1)<1e-12 for g in fit['source'].values() for row in g)
names=[d['book'] for d in books]
def rows(label,mode):
    return [json.loads(x)for x in (b/(label+'.'+mode)).read_text().splitlines()]
for d in books:
    label=d['book']
    words=(b/(label+'.words')).read_text().splitlines()
    table={}
    for w in words[:1024]:table.setdefault(w,len(table))
    warm=len(table)
    data=rows(label,'full')
    assert len(data)==3072 and data==rows(label,'reverse')
    cut=rows(label,'cut')
    assert cut==[x[:6]+[x[6][:10]+[x[6][3]]*8]+x[7:] for x in data] or all(all(abs(q-x[6][3])<1e-95 for q in x[6][10:]) for x in cut)
    for i,(t,w,y,k,g,z,p,n,h,c) in enumerate(data,1024):
        assert t==i and w==words[t] and n==8
        assert k==(0 if w not in table else (1 if table[w]<warm else 2))
        assert y==table.setdefault(w,len(table))
        assert g==2*(3 if h>=2 else 0 if c==0 else 1 if c<8 else 2)+int(words[t-1] in words[32*(t//32)-32:t-1])
        assert len(p)==18 and (k!=0 or sum(p[1:])==0)
    for mode in ['cheap','fixed','random','none']:
        for x,a in zip(data,rows(label,mode),strict=True):
            assert x[:6]==a[:6] and x[6][:10]==a[6][:10] and a[7]==int(mode!='none' and fit['schedule'][x[4]]<8)
            for j,p in enumerate(a[6][10:]):
                keep={'cheap':fit['schedule'][x[4]],'fixed':0,'random':((x[0]*2654435761)>>16)%8,'none':8}[mode]
                assert p==(x[6][j+10] if j==keep and a[7] else x[6][3])
    for model,gate in fit['source'].items():
        loss=math.fsum(-math.log2(math.fsum(v*q for v,q in zip(gate[x[4]],x[6])))for x in data[1024:])/2048
        assert abs(loss-d['results'][model]['bits'])<1e-10
    print(label,len(table),warm,'form IDs, bins, calls, removals, held gate scores and reversed aliases verified')
    assert all(sum(v['n'])==2048 for v in d['results'].values())
for m in books[0]['results']:
    a=[x['results'][m] for x in books]
    means=[round(x['bits'],6)for x in a]
    n=[sum(x['n'][i]for x in a) for i in range(3)]
    loss=[sum(x['sum'][i]for x in a) for i in range(3)]
    print(m,*(round(sum(x[k] for x in a)/4,7) for k in ['bits','binary','brier','forecast']),*(round(x/y,5)for x,y in zip(loss,n)),means)
print('novel warm repeat',n)
for m1,m2 in [('memory','context'),('static','context'),('cut','context'),('scratch_1024','transfer_64'),('pooled_memory','pooled')]:
    gains=[x-y for d in books for x,y in zip(d['results'][m1]['blocks'],d['results'][m2]['blocks'])]
    print(m1,m2,'won',sum(x>0 for x in gains),'of',len(gains),'net',sum(gains),'best',max(gains),'worst',min(gains))
for m in ('full','cut','cheap','random','fixed','none'):
    stats=Counter()
    for name in names:
        r=json.loads((b/(name+'.'+m+'.log')).read_text().splitlines()[-1])
        stats.update(dict(calls=r['calls'],pushes=r['pushes'],ns=r['timing_ns'][3]))
    print(m,dict(stats))
