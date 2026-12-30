"""Check the full/screened comparison with the surviving child ids."""
from pathlib import Path
from collections import Counter,defaultdict
import json
stat=defaultdict(Counter)
for m in map(json.loads,open('runs/joint/joint.model')):
    for n in m['input']['base']['counts']:
        cond=m['input']['repeated'],n
        rows={u['arm']:u for u in m['rows'] if u['n']==n}
        b=rows['both'];r=rows['random'];a=rows['split'];q=rows['both_bad']
        assert a['plain']['fit']==a['fast']['fit']
        assert a['plain']['program']==a['fast']['program']
        inside=set(a['fast']['program']).issubset(b['ids'])
        if inside:assert b['fast']['fit']>0
        stat[cond].update(total=1,identical=(b['ids']==r['ids']),bad=(b['ids']==q['ids']),inside=int(inside),survivors=a['fast']['fit'],found=int(b['fast']['fit']>0))
for key in sorted(stat):print(key,dict(stat[key]))
