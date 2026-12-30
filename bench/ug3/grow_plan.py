from pathlib import Path
import sys,json
p=Path(sys.argv[1]);dev=sys.argv[2]=='dev'
json.dump(dict(spec=['gfit'],model=['gtest']),open(p/'commands.json','x'))
with (p/'academy.spec').open('x') as f:
 for j in range(2 if dev else 24):
    print(json.dumps(dict(seed=(52480 if dev else 5250000)+j,k=5,n=13,width=4,labels=[1,2,3,4,6,12],tests=32,budget=dict(fast=True,depth=40,states=13500,links=18000,pages=1500000,checks=8000000))),file=f)
