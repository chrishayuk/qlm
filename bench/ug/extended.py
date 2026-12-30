"""Remaining held-back dictionaries. Change only the explicit verification budget."""
from reproduce import *
root=pl.Path('runs/extended')
spec=root/'remaining.model'
source=pl.Path('runs/joint/packed-12-192-2.model')
assert digest(source)==json.load(open('runs/joint/models.json'))[source.name]
data=source.read_bytes().splitlines(keepends=True)[4:]
assert len(data)==12 and all(r.count(b'"audit_cap":0,')==1 for r in data)
adapted=b''.join(data).replace(b'"audit_cap":0,',b'"audit_cap":4096,')
if sys.argv[1]=='seal':spec.open('xb').write(adapted)
assert spec.read_bytes()==adapted
pins={str(p):digest(p) for p in [source,spec,root/'EXTENDED.md',root/'extended.py',pl.Path('reproduce.py'),*[pl.Path('runs')/d/k/'ug' for d in ['','clean'] for k in ['fold','revisit']]]}
if sys.argv[1]=='seal':save(root/'freeze.json',pins)
assert json.load(open(root/'freeze.json'))==pins
def key(row):return row['seed'],row['kind'],row.get('n',row.get('position')),row.get('mode')
def read(k,stage):
    path=root/(k+'.'+stage)
    exe=pl.Path('runs')/('' if stage=='forward' else 'clean')/k/'ug'
    if not path.exists() and sys.argv[1]=='execute':
        execute(exe.resolve(),[k,stage],spec,path)
    r=json.load(open(str(path)+'.receipt'))
    assert r['binary']==digest(exe) and r['input']==digest(spec) and r['status']==0 and r['output']==digest(path)
    a=list(load(path))
    print(k,stage,len(a),'rows',round(r['seconds'],2),'seconds',r['rss'],'peak',flush=True)
    z={key(row):clean(row) for row in a}
    assert len(z)==len(a)==(1692 if k=='fold' else 144)
    assert {x[0] for x in z}=={v['spec']['seed'] for v in load(spec)}
    return z
if sys.argv[1]!='seal':
    for k in ['fold','revisit']:
        a=read(k,'forward')
        b=read(k,'reverse')
        assert a==b
        if k=='fold':
            for policy in ['hold','release','wide']:
                v=[r for r in a.values() if r['mode']==policy]
                print(policy,'stops',sum(r['total']==0 for r in v),'complete paths',sum(r['total'] for r in v),flush=True)
                if policy=='wide':
                    assert all(r['total']==4096 for r in v)
                    for group in ['alias','echo','adjacent']:
                        print(group,'maximum layer sizes',sorted({r['peak'] for r in v if r['n']==12 and r['kind']==group}),flush=True)
        else:
            print('restored',sum(r['restored'] for r in a.values()),flush=True)
            v=[r for r in a.values() if r['kind']=='alias' and r['position']==6]
            print('alias sixth',len(v),*[sum(r[q] for r in v) for q in ['history','ref','value']],flush=True)
            assert all(r['restored']==13 for r in a.values())
            assert all(r['history']==0 for r in a.values() if r['kind']=='idle' or r['position']==0)
