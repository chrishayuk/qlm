"""Aggregate every frozen arm including null fits."""
import collections, csv, json, statistics, sys
from pathlib import Path
root=Path(sys.argv[1])
data=root/'evaluation'
rows=collections.defaultdict(list)
for line in (data/'results.jsonl').read_text().splitlines():
    d=json.loads(line)
    rows[d['test'],d['method']].append(d)
assert len(rows)==76 and sum(map(len,rows.values()))==2096
def med(values):
    return statistics.median(values)
with (root/'summary.csv').open('w') as dest:
    w=csv.writer(dest)
    w.writerow('task method runs fit16 fit128 exact96 read96 hits held probes_med steps_med us_med masks_med screen_med setup_us_med policy_us_med'.split())
    for (tag,name),r in sorted(rows.items()):
        good=[a for a in r if a['graph']]
        assert len(r)==(4 if '_' in tag else 32)
        w.writerow([tag,name,len(r),sum(a['tried']<=16 for a in good),len(good),sum(a['quality'][0]==96 for a in good),sum(a['quality'][1]==96 for a in good),sum(a['quality'][0] for a in good),96*len(good),*[med(a.get(q,0) for a in r) for q in ['tried','steps','us','masks','screen','setup_us','fit_us']]])
ops=json.loads((data/'operations.json').read_text())
print('distinct graphs',len(ops))
print('cuts',collections.Counter((needed,result) for o in ops.values() for _,_,needed,result in o['cuts']))
print('sources',collections.Counter((q['test'],q['entry']) for r in rows.values() for q in r if q['method']=='history' and q.get('entry',None) in (0,1,2,3)))
for tag in ['second-1','second-2','second-10','second-100','second-1000','weak-100','third-100','first-100']:
    def wins(m):
        return {x['seed'] for x in rows[tag,m] if x['quality'] and x['quality'][0]==96}
    h=wins('history')
    print(tag,'hist win/loss/tie',[(m,len(h-wins(m)),len(wins(m)-h),32-len(wins(m)^h)) for m in ['echo','random','direct','uct']])
cost=[json.loads(line) for line in (root/'train/cost.jsonl').read_text().splitlines()]
print('cost seconds, rss',sum(t['seconds'] for t in cost),max(t['rss'] for t in cost))
