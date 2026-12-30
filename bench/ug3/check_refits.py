"""Bind independent fit/evaluation proofs to their matching frozen inputs and outputs."""
from confirm_all import semantic
from verify_bundle import plans,read,sha
from pathlib import Path
import sys,json
if not __debug__:raise SystemExit('Run without -O')
expected={}
for d in plans():
    spec=read(d/'freeze.json')
    if spec['kind']!='final':continue
    for group in spec['groups']:
        for stage in ['model','eval']:expected[d.name,group,stage]=d/(group+'.'+stage)
seen=set();bins=set();measured=0;lines=0
for proof in sys.argv[1:] or sorted(Path('receipts').glob('refit*.jsonl')):
    for raw in Path(proof).read_text().splitlines():
        x=json.loads(raw)
        idx=x['study'],x['group'],x['stage']
        expectedfile=expected[idx];spec=expectedfile.with_suffix('.spec')
        assert x['match'] is True and idx not in seen
        assert x['count']==sum(1 for row in spec.open())
        assert x['spec']==sha(spec)
        assert x['frozen']==sha(expectedfile)
        assert x['normalized']==semantic(expectedfile)
        lines+=x['count'];measured+=x['seconds']
        seen.add(idx);bins.add(x['executable'])
assert seen==set(expected),(len(seen),sorted(set(expected)-seen))
assert len(bins)==1
print(len(expected)//2,'validated qualifications,',lines//2,'fresh fits and',lines//2,'fresh assessments')
print('New executable',bins.pop())
print('Combined child wall seconds',round(measured,3))
print('Normalized key exclusions are us and *_us only')
