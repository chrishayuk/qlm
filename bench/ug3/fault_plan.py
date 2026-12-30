from pathlib import Path
import json,sys
p=Path(sys.argv[1]);dev=sys.argv[2]=='dev'
json.dump(dict(spec=['fit'],model=['test']),open(p/'commands.json','x'))
with (p/'repairs.spec').open('x') as f:
 for j in range(3 if dev else 48):
    for condition in ['source','switch','cut','reverse','extend','double','clean']:
        print(json.dumps(dict(seed=(20001 if dev else 2010000)+j,condition=condition,k=5,depth=3+(j%2),labels=4,n=24,tests=48,cap=96,bound=200000,probes=16)),file=f)
