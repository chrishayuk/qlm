"""Aggregate an independent finite witness construction under two occurrence conventions."""
from metrics import *
from validate import strip
from verify import digest
root=ROOT/'equality'
info=json.loads((root/'freeze.json').read_text())
for k,h in info['files'].items():assert digest(root/k)==h
data=co.defaultdict(list)
for k,names in info['specs'].items():
    for name in names:
        for stage in ['eval','replay']:
            v=json.loads((root/(name+'.'+stage+'.receipt')).read_text())
            assert v['input']==info['fromModels'][k][name+'.model'] and v['output']==digest(root/(name+'.'+stage))
            assert v['status']==0 and v['binary']==info['files']['ug']
        for a,b in zip(read('equality',name),read('equality',name,'replay'),strict=True):
            assert strip(a)==strip(b)
            assert a['grade']['n']==80
            data[k,name if k=='flat' else 'paired',a['method']].append(a)
with open('tables/equality.csv','w') as f:
    w=csv.writer(f)
    w.writerow('source group method seeds shape order whole_histories hit refs trace self_payload self_fresh self_stable rechecked'.split())
    for key,v in data.items():
        start,n=(540000,64) if key[0]=='flat' else (660000,96)
        assert len(v)==n and {x['seed'] for x in v}==set(range(start,start+n))
        w.writerow([*key,n,sum(a['shape'] for a in v),sum(a['order'] for a in v),
           sum(a['grade']['trace']==80 for a in v),
           *[sum(a['grade'][x] for a in v) for x in ['hit','refs','trace']],
           *[sum(a[x] for a in v) for x in ['self_payload','self_fresh','self_stable','rechecked']]])
