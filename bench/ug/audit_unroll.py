from metrics import *
path=ROOT/'unroll'
initial={(r['id'],r['seed'],r['part']):r['pred'] for r in read('confirm','loop-08-12') if r['mode']=='guard'}
v=co.defaultdict(list)
for a,b in zip(rows(path/'observed.jsonl'),rows(path/'replay.jsonl'),strict=True):
    assert a==b
    pred=initial.pop((a['id'],a['seed'],a['part']))
    assert pred==a['pred'] and len(pred)==a['n']
    v[a['part']].extend(a['data'])
assert not initial
for k,vals in v.items():print(k,len(vals),'mean steps',round(st.mean(x[1] for x in vals),3),'ended',sum(x[2] for x in vals),'full trace or bounded prefix',sum(x[3] for x in vals))
