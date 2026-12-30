from pathlib import Path
import sys,json
p=Path(sys.argv[1]);dev=sys.argv[2]=='dev'
json.dump(dict(spec=['hfit'],model=['htest']),open(p/'commands.json','x'))
with (p/'wires.spec').open('x') as f:
 for j in range(3 if dev else 24):
    for style in ['synthetic','time']:
        course=dict(seed=(11364 if dev else 11340000)+j,style=style,labels=96,tests=32 if dev else 96,cap=dict(lexical=True,depth=9,reach=4096,guards=6000,clauses=12,support=6,gain=3,literals=24,checks=10000000))
        print(json.dumps(dict(course=course,bounds=dict(depth=5,probe=2,slots=1600,cell=5,pairs=2000000,work=4000000,alternatives=20000))),file=f)
