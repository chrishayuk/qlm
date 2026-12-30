from pathlib import Path
import sys,json
p=Path(sys.argv[1]);dev=sys.argv[2]=='dev'
json.dump(dict(spec=['afit'],model=['atest']),open(p/'commands.json','x'))
with (p/'recode.spec').open('x') as f:
 for j in range(2 if dev else 24):
    course=dict(seed=(14364 if dev else 14340000)+j,style='time',labels=120,tests=40 if dev else 72,cap=dict(lexical=True,depth=9,reach=4096,guards=6000,clauses=12,support=6,gain=3,literals=24,checks=10000000))
    print(json.dumps(dict(course=course,epochs=[24,48,72,96,120,120],prefix=[2,4,8,16],cap=8000,limits=dict(depth=8,probes=2,width=1200,checks=300000,conditions=256,words=48,min=3))),file=f)
