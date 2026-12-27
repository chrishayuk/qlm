"""Paired diagnostics. Resample identical documents in each comparison."""
from pathlib import Path
import json,sys,random,statistics
folder=Path(sys.argv[1])
rows=[json.loads(s) for s in (folder/'second/contrasts.jsonl').read_text().splitlines()]
assert len(rows)==18
def interval(diff):
    rng=random.Random(88412)
    entries=sorted(sum(rng.choices(diff,k=256))/256 for _ in range(5000))
    return [statistics.mean(diff),entries[124],entries[4874]]
for size in [64,16384]:
    r={d['name']:d for d in rows if d['n']==size}
    src=json.loads((folder/'runs'/f'{size}-1061.jsonl').open().readline())['fit']
    assert r['full']['gate']==src['graph'] and r['memory']['gate']==src['memory']
    print(size,'all losses',[(k,round(v['bits'],6)) for k,v in r.items()])
    for a,b in [('memory','full'),('a0','full'),('sharp','sharp_aligned'),('sharp','sharp_seven'),('full','aligned')]:
        dif=[x-y for x,y in zip(r[a]['story'],r[b]['story'],strict=True)]
        print(size,a,b,*(round(x,7)for x in interval(dif)),sum(x>0 for x in dif))
