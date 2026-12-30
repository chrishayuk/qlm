from pathlib import Path
import sys,json
p=Path(sys.argv[1]);dev=sys.argv[2]=='dev'
json.dump(dict(spec=['vfit'],model=['vtest']),open(p/'commands.json','x'))
def piece(name,start,n):return dict(book=name,start=start,n=n)
a='pride_and_prejudice';b='moby_dick';c='frankenstein'
panels=[piece(c,46000,768)] if dev else [piece(a,67900,2944),piece(b,111200,4096),piece(c,18800,4096)]
with (p/'read.spec').open('x') as f:
 for j in range(1 if dev else 4):
    s=(1600 if dev else 3500+7500*j)
    spec=dict(sample=piece(c if dev else a,s,480 if dev else 1920),validate=piece(c if dev else a,s+2200,512),panels=panels,seed=(17397 if dev else 17300000)+j,width=24,packet=120,batch=256,rounds=6,arms=['plain','prior','noise'],limit=dict(depth=8,probes=2,width=1200,checks=300000,conditions=256,words=48,min=3))
    print(json.dumps(spec),file=f)
