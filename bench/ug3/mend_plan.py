from pathlib import Path
import sys,json
p=Path(sys.argv[1]);dev=sys.argv[2]=='dev'
json.dump(dict(spec=['xfit'],model=['xtest']),open(p/'commands.json','x'))
with (p/'interval.spec').open('x') as f:
 for j in range(1 if dev else 16):
    s=dict(seed=(72558 if dev else 7270000)+j,k=5,n=13,width=4,labels=[12],tests=32,budget=dict(fast=True,depth=40,states=13500,links=18000,pages=1500000,checks=8000000))
    print(json.dumps(dict(s=s,cap=180000,depth=10,width=8192,sample=180000)),file=f)
