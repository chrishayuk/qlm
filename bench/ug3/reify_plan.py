from pathlib import Path
import sys,json
p=Path(sys.argv[1]);dev=sys.argv[2]=='dev'
json.dump(dict(spec=['rfit'],model=['rtest']),open(p/'commands.json','x'))
with (p/'return.spec').open('x') as f:
 for j in range(4 if dev else 48):
    print(json.dumps(dict(seed=(93584 if dev else 9290000)+j,depth=4,episodes=5,labels=12,tests=40,budget=dict(fast=True,depth=8,states=16000,links=56000,pages=1500000,checks=9000000))),file=f)
