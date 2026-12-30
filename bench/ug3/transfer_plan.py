from pathlib import Path
import sys,json
p=Path(sys.argv[1]);dev=sys.argv[2]=='dev'
json.dump(dict(spec=['tfit'],model=['ttest']),open(p/'commands.json','x'))
with (p/'twins.spec').open('x') as f:
 for j in range(2 if dev else 40):
    print(json.dumps(dict(seed=(62501 if dev else 6260000)+j,k=6,length=8,source=12,alias=8,extra=[0,1,2,4,8],tests=48,limit=dict(fast=True,depth=18,states=6000,links=9000,pages=1200000,checks=5000000))),file=f)
