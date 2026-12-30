from pathlib import Path
import sys,json
p=Path(sys.argv[1]);dev=sys.argv[2]=='dev'
json.dump(dict(spec=['wfit'],model=['wtest']),open(p/'commands.json','x'))
with (p/'unlabelled.spec').open('x') as f:
 for j in range(2 if dev else 20):
    for depth in [2,4,6]:
        print(json.dumps(dict(seed=(82558 if dev else 8280000)+j,depth=depth,labels=20,tests=16 if dev else 40,budget=dict(fast=True,depth=8,states=30000,links=130000,pages=4000000,checks=15000000))),file=f)
