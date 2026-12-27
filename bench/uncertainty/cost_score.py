"""External utility accounting, only after the Rust decisions are frozen."""
from pathlib import Path
import collections,hashlib,sys,json
d=Path(sys.argv[1])
def get(p):return json.loads((d/p).read_text())
policies=get('allocation.json')
plans=get('plans.json')
assert len(plans)==525
cases={}
for folder in sorted((d/'future').iterdir()):
    assert hashlib.sha256((folder/'learner/selection.json').read_bytes()).hexdigest()==(folder/'learner/seal').read_text()
    logs=get(folder/'learner/selection.json')['logs'];held=get(folder/'verify/held.json')['outputs']
    for i,(l,x) in enumerate(zip(logs,held,strict=True)):cases[folder.name,i]=(l,x)
for j,p in enumerate(policies):
    print(p['price'],p['early_choice'],p['late_choice'])
    report=collections.defaultdict(collections.Counter)
    for entry in plans:
        l,x=cases[entry['bank'],entry['i']]
        for m,a in entry['plans'][j].items():
            r=report[m]
            v=x['scores'].get(a)
            r['labels']+=4 if a in ['pass','active4'] else 33
            r['work']+=l.get(a,{}).get('steps',0)
            r[a]+=1
            if v is None:r['abstain']+=1
            elif v['test'][0]==128:r['success']+=1
            else:r['error']+=1
            if x['family']!='member' and a=='active4' and v:r['false_accept']+=1
            if x['family']=='member' and v and v['test'][0]==128:r['known']+=1
    for k,v in report.items():
        assert sum(v[m]for m in ['error','abstain','success'])==525
        v['net']=(v['success']-v['error']-p['price']*(0.002*v['labels']+5e-8*v['work']))/525
        print(k,*(v[f]for f in ['success','error','abstain','labels','work','known','false_accept','fresh','compose']),round(v['net'],5))
