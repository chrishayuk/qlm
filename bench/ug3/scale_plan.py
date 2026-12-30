from pathlib import Path
import sys,json
p=Path(sys.argv[1]);dev=sys.argv[2]=='dev'
json.dump(dict(spec=['sfit'],model=['stest']),open(p/'commands.json','x'))
with (p/'joint.spec').open('x') as f:
 for j in range(1 if dev else 6):
    def put(k=5,n=17,labels=10,ln=8,pal=0,erase=0,aliases=0,ref=1200000,wide=False):
        for fast in ([True] if wide else [False,True]):print(json.dumps(dict(seed=(32510 if dev else 3230000)+j,k=k,n=n,labels=labels,len=ln,palate=pal,erase=erase,aliases=aliases,reference=ref,tests=48,budget=dict(fast=fast,depth=24,states=760000 if wide else 140000,links=800000 if wide else 240000,pages=8000000,checks=260000000))),file=f)
    for ln in [2,4,6,8,10,12,14]:put(k=6,ln=ln)
    for k in [2,3,4,5,8,12]:put(k=k)
    for labels in [1,2,4,12,24,48]:put(k=5,labels=labels,ln=10,pal=4)
    for erase in [0,20,50]:put(4,9,6,7,3,erase)
    for i in [0,1,2,3,4,5,6,8]:put(6,17,10,10,0,0,10-i)
    put(k=6,ln=14,wide=True)
    for depth in [12,16,20,24]:put(6,17,10,depth,0,0,10)
