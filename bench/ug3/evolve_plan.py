from pathlib import Path
import sys,json
p=Path(sys.argv[1]);dev=sys.argv[2]=='dev'
json.dump(dict(spec=['efit'],model=['etest']),open(p/'commands.json','x'))
with (p/'tape.spec').open('x') as f:
 for j in range(2 if dev else 20):
    for style in ['time','synthetic']:
        course=dict(seed=(13364 if dev else 13340000)+j,style=style,labels=120,tests=40 if dev else 72,cap=dict(lexical=True,depth=9,reach=4096,guards=6000,clauses=12,support=6,gain=3,literals=24,checks=10000000))
        print(json.dumps(dict(course=course,expose=[24,48,72,96,120,120],arms=['ordered','joint','reverse','scramble','fixed','linear','noise'],limits=dict(depth=8,probes=2,width=1200,checks=300000,conditions=256,words=48,min=3))),file=f)
