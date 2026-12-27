"""Report the open-set follow-up separately."""
import json,sys,hashlib,collections
from pathlib import Path
root=Path(sys.argv[1])
for path,key in json.loads((root/'seal.json').read_text()).items():
    assert hashlib.sha256((root/path).read_bytes()).hexdigest()==key
t=collections.defaultdict(list)
for d in sorted(p for p in root.iterdir() if p.is_dir()):
    sel=json.loads((d/'learner/selection.json').read_text())
    held=json.loads((d/'verify/held.json').read_text())
    assert len(held['outputs'])==len(sel['logs'])==175
    print(d.name,*(sel[k] for k in ['base_work','joint_work','base_us','joint_us']))
    for r in held['outputs']:
        for arm,x in r['scores'].items():
            if arm in ['compose','fresh']:continue
            t[arm,r['family']=='member'].append((d.name,bool(x),bool(x) and x['test'][0]==128))
for arm,m in sorted(t):
    if m:
        def report(g):
            a=t[arm,g]
            return [sum(row[1+int(g)]for row in a if row[0]==s)for s in sorted(set(x[0]for x in a))]
        print(arm,sum(report(True)),report(True),sum(report(False)),report(False))
