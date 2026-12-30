from pathlib import Path
import sys,json
p=Path(sys.argv[1]);dev=sys.argv[2]=='dev'
json.dump(dict(spec=['lfit'],model=['ltest']),open(p/'commands.json','x'))
with (p/'stories.spec').open('x') as f:
 for j in range(2 if dev else 16):
    for style in ['active','mixed','time']:
        print(json.dumps(dict(seed=(10364 if dev else 10340000)+j,style=style,labels=96,tests=32 if dev else 96,cap=dict(lexical=True,depth=9,reach=4096,guards=6000,clauses=12,support=6,gain=3,literals=24,checks=10000000))),file=f)
