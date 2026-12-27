"""Post-hoc analysis only. No decision reaches a model."""
import collections,statistics,json,gzip,sys
from pathlib import Path
root=Path(sys.argv[1])
single=collections.Counter()
for p in sorted((root/'final').glob('*/verify/held.json')):
    sel=json.loads((p.parent/'selection.json').read_text())
    cases=json.loads(p.read_text())['outputs']
    for g,l in zip(cases,sel['logs'],strict=True):
        x=g['scores']['active4']
        single[g['family']=='member',min(l['active_sizes'][-1],2),bool(x and x['test'][0]==128)]+=1
        assert all(not y or y['test'][1]==128 for y in g['scores'].values())
print('member, survivors capped at two, held all correct',single)
for name in ['single-plain','single-order','single-align','both-plain','both-align','both-align-history','both-look-align']:
    costs=[];miss=collections.Counter()
    for f in sorted((root/'matched').glob('*/'+name+'.json')):
        j=json.loads(f.read_text())
        costs.append((j['fit']['expansions'],j['fit']['work']))
        if j['checkpoint']:
            data=json.loads((root/'inputs/v01'/f.parent.name/'held.json').read_text())
            for line,e in zip(gzip.open(f.with_suffix('.jsonl.gz')).readlines()[1:],sum(data.values(),[]),strict=True):
                term=json.loads(line)['distribution']['evidence']['decisions'][0]['terms']
                w=e['prompt'].split()
                if term['reads']!=[len(w)-2]:miss[len(w),len(set(w)),str(term['reads'])]+=1
    assert len(costs)==4
    print(name,*(statistics.median(c) for c in zip(*costs)),miss)
