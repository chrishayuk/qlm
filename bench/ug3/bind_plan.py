from pathlib import Path
import sys,json
p=Path(sys.argv[1]);dev=sys.argv[2]=='dev'
json.dump(dict(spec=['bfit'],model=['btest']),open(p/'commands.json','x'))
with (p/'incidence.spec').open('x') as f:
 for j in range(2 if dev else 24):
    for d in [2,4,6]:
        print(json.dumps(dict(seed=(42515 if dev else 4240000)+j,depth=d,labels=16,tests=16 if dev else 48,ranks=6,budget=dict(fast=True,depth=8,states=18000,links=56000,pages=1200000,checks=8000000))),file=f)
