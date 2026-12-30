"""Check claims about deployment equivalence on sealed paired results."""
import json,itertools
from pathlib import Path
from verify_bundle import normal
r=Path('runs/twins')
def load(name):
    for v in open(r/name): yield json.loads(v)
folds=cases=0
for a,b,y,z in itertools.zip_longest(*(load(v) for v in ['silent.model','twins.model','silent.eval','twins.eval'])):
    assert normal(a['sources'])==normal(b['sources'])
    assert a['arms']==b['arms'] and a['cfg']==b['cfg']
    assert a['silent'] and not b['silent']
    assert a['cfg']['seed']==y['seed']==z['seed']
    for i in [0,1]:
        u,v=a['targets'][i],a['targets'][1-i]
        assert u['scene']==v['scene'] and u['stream']==v['stream']
        assert normal(u['fits']['library'])==normal(v['fits']['swapped'])
        for name in ['tier','strata','scratch','straight','union']:
            assert normal(u['fits'][name])==normal(v['fits'][name])
    folds+=1
    def predictions(panel):
        return {(v['regime'],v['condition'],item['n'],item['name']):item['out']['selected'] for v in panel['results'] for item in v['rows']}
    P,Q=predictions(y),predictions(z)
    for name in ['standard','absent','frequent']:
        for n in [4,16]:
            for k in [0,1]:
                assert P[name,k,n,'library']==Q[name,k,n,'library']==P[name,1-k,n,'swapped']
                if n==16:cases+=len(P[name,k,n,'library'])
                for arm in ['strata','tier','scratch','straight','union']:
                    assert P[name,k,n,arm]==P[name,1-k,n,arm]
print('seed pairs',folds,'matched and cross-swapped comparisons at 16 labels',cases)
