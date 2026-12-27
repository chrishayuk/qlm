"""Timing aggregation and v0.4 winner comparison."""
from pathlib import Path
import sys,json
from collections import Counter
b=Path(sys.argv[1])
s=Counter()
for p in sorted((b/'probe').glob('*.json')):
    a=json.loads(p.read_bytes())
    cache=json.loads((b/'cached'/p.name).read_bytes())
    assert len(a['all'])*a['repeat']==cache['probes']
    s.update(cache)
    for x in a['all']:
        s.update({k:x[k] for k in ('probe','cold','probe_ns','cold_ns')})
    if len(sys.argv)>2:
        prev=json.loads((Path(sys.argv[2])/'probes'/p.name).read_bytes())
        assert prev['base']==a['base']
        assert [x['winner'] for x in prev['all']]==[x['winner'] for x in a['all']]
print(dict(s))
