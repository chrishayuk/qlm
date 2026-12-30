from pathlib import Path
import sys,json
p=Path(sys.argv[1]);dev=sys.argv[2]=='dev'
json.dump(dict(spec=['ufit'],model=['utest']),open(p/'commands.json','x'))
with (p/'allowance.spec').open('x') as f:
 for j in range(1 if dev else 24):
    course=dict(seed=(19670 if dev else 19670000)+j,style='time',labels=120,tests=40 if dev else 72,cap=dict(lexical=True,depth=9,reach=4096,guards=6000,clauses=12,support=6,gain=3,literals=24,checks=10000000))
    cfg=dict(course=course,epochs=[24,48,72,96,120,120],prefix=[24],cap=8000,limits=dict(depth=8,probes=2,width=1200,checks=300000,conditions=256,words=48,min=3))
    for steps,cap in [(2,4),(6,4),(12,4),(12,1),(12,2)]:
        print(json.dumps(dict(setup=dict(cfg=cfg,width=32,rounds=steps,kinds=["long","symbolic"]),max_imports=cap,arms=["bank","empty"] if cap==4 else ["bank"])),file=f)
