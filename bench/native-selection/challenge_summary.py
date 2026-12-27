import collections, csv, json, statistics, sys
from pathlib import Path
root=Path(sys.argv[1])
rows=collections.defaultdict(list)
for line in (root/'evaluation/results.jsonl').read_text().splitlines():
    d=json.loads(line)
    rows[d['test'],d['method']].append(d)
assert len(rows)==72 and sum(map(len,rows.values()))==1152
med=statistics.median
with (root/'summary.csv').open('w') as dest:
    w=csv.writer(dest)
    w.writerow('task method runs fit16 fits exact96 read96 hits held probes_med steps_med us_med exact_direct_med exact_history_med setup_us_med policy_us_med rank_us_med'.split())
    for (tag,name),r in sorted(rows.items()):
        good=[a for a in r if a['graph']]
        assert len(r)==16
        extra=[json.loads((root/'stress'/a['source']).read_text())['tournament']['extra'] for a in r]
        w.writerow([tag,name,len(r),sum(a['tried']<=16 for a in good),len(good),sum(a['quality'][0]==96 for a in good),sum(a['quality'][1]==96 for a in good),sum(a['quality'][0] for a in good),96*len(good),*[med(a[q] for a in r) for q in ['tried','steps','us']],*[med(len(a['solutions'][i]) for a in extra) for i in range(2)],*[med(a[q] for a in r) for q in ['setup_us','fit_us']],med(a['rank_us'] for a in extra)])
ops=json.loads((root/'evaluation/operations.json').read_text())
print('graphs',len(ops),'cuts',collections.Counter((needed,result) for o in ops.values() for _,_,needed,result in o['cuts']))
