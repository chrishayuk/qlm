from pathlib import Path
import sys,json
p=Path(sys.argv[1]);dev=sys.argv[2]=='dev'
json.dump(dict(spec=['ifit'],model=['itest']),open(p/'commands.json','x'))
with (p/'length.spec').open('x') as f:
 for j in range(2 if dev else 20):
    course=dict(seed=(12364 if dev else 12340000)+j,style='time',labels=96,tests=40 if dev else 72,cap=dict(lexical=True,depth=9,reach=4096,guards=6000,clauses=12,support=6,gain=3,literals=24,checks=10000000))
    print(json.dumps(dict(course=course,feedback=32,bounds=dict(depth=5,probe=2,slots=1600,cell=5,pairs=2000000,work=4000000,alternatives=20000),pol=dict(unroll=5,min=4,words=64,budget=50000))),file=f)
