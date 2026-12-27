"""Verify seals and aggregate every arm. No selection here."""
from pathlib import Path
import hashlib,json,csv,sys,statistics,collections
root=Path(sys.argv[1])
seal=json.loads((root/'seal.json').read_text())
for f,h in seal.items():assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h
groups=collections.defaultdict(list)
cost=[];jobs=[json.loads(x) for x in (root/'jobs.jsonl').read_text().splitlines()]
for s in sorted(d for d in root.iterdir() if d.is_dir()):
    log=json.loads((s/'learner/selection.json').read_text())
    out=json.loads((s/'verify/held.json').read_text())
    fit=json.loads((s/'generator/worlds.json').read_text())['cost']
    goals=json.loads(next(j['stdout'] for j in jobs if j['case']==s.name and j['command']=='goals'))
    assert log['register_permutation_equal'] and log['rename_equal']
    assert len(out['outputs'])==len(log['logs'])==175
    src=out['source']
    print(s.name,'source all',sum(row[0]==128 for row in src),'classes',goals['probe_classes'],'partial',goals['partial'],'exp',fit['expansions'],'index',log['build_steps'],'steps',log['build_us'],'us',log['cache_keys'],'cache keys')
    for l,g in zip(log['logs'],out['outputs'],strict=True):
        group=g['family']
        for method,x in g['scores'].items():
            if method in ['compose','fresh'] and group=='member':continue
            groups[group,method].append((s.name,x,l))
        cost.append(l)
with (root/'summary.csv').open('w') as f:
    w=csv.writer(f);w.writerow('family method n returned id all128 hits asked_points refusals seeds'.split())
    for (name,method),rows in sorted(groups.items()):
        ok=[x for _,x,_ in rows if x]
        wins=sum(x['test'][0]==128 for x in ok)
        ids=sum(x['hit'] for x in ok)
        w.writerow([name,method,len(rows),len(ok),ids,wins,sum(x['test'][0] for x in ok),128*len(rows),sum(x['test'][2] for x in ok),'/'.join(str(sum(bool(x) and x['test'][0]==128 for z,x,l in rows if z==s)) for s in sorted(set(z for z,_,_ in rows)))])
        if method in ['fresh','compose']:
            print(name,method,collections.Counter(l[method]['status'] for z,x,l in rows),'median exp',statistics.median(l[method]['exp'] for z,x,l in rows),'median steps',statistics.median(l[method]['steps'] for z,x,l in rows))
for key in ['rows_scanned','cached_scans','checks','active_us','cached_ns','index_ns','direct_ns','direct_exp','direct_steps']:
    print(key,'median',statistics.median(r[key]for r in cost),'total',sum(r[key] for r in cost))
for m in ['passive4','shared4','active2','active4','full','opaque4','corrupt4','tolerant4']:
    a=groups['member',m]
    b=[x for name in ('pair','triple','novel')for x in groups[name,m]]
    print(m,'false accept',sum(bool(x) for _,x,_ in b),'false reject',sum(not x for _,x,_ in a))
for m in ['passive4','shared4','central4']:
    def success(v):return v and v['test'][0]==128
    print('active4 vs',m,collections.Counter((bool(success(a[1])),bool(success(b[1])))for a,b in zip(groups['member','active4'],groups['member',m])))
print('max RSS',max(j['maxrss']for j in jobs),'wall',sum(j['wall'] for j in jobs))
