"""Run and verify counterfactual execution on the actual fitted likelihood columns."""
import sys,subprocess,json
from pathlib import Path
exe,src,out=map(lambda s:Path(s).resolve(),sys.argv[1:])
out.mkdir()
sums=[0]*5
for folder in sorted(src.glob('*/learn')):
    run=subprocess.run([exe,folder/'responses.json','512','3'],timeout=120,check=True,capture_output=True)
    (out/(folder.parent.name+'.json')).write_bytes(run.stdout)
    r=json.loads(run.stdout);f=json.loads((folder/'fitted.json').read_text())
    assert r['base'][0]==f['weights']['hard'].index(1)
    for case in r['all']:
        costs=f['columns'].copy()
        i=case['replace'];costs[i]=costs[(i+1)%len(costs)]
        assert case['winner'][0]==min(range(len(costs)),key=costs.__getitem__)
    data=[sum(p[k]for p in r['all']) for k in ['probe','cold','probe_ns','cold_ns']]+[sum(r['base']!=p['winner']for p in r['all'])]
    print(folder.parent.name,r['rows'],r['initial'],*data)
    sums=[x+y for x,y in zip(sums,data)]
print('total',*sums)
