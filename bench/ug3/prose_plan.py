from pathlib import Path
import sys,json
p=Path(sys.argv[1]);dev=sys.argv[2]=='dev'
json.dump(dict(spec=['pfit'],model=['ptest']),open(p/'commands.json','x'))
def sl(book,start,n):return dict(book=book,start=start,n=n)
a='pride_and_prejudice';b='moby_dick';c='frankenstein'
tests=[sl(c,44000,2048)] if dev else [sl(a,80000,4096),sl(b,206000,8192),sl(c,72600,2048)]
with (p/'words.spec').open('x') as f:
 for n in ([8192] if dev else [8192,16384,32768]):
    for arm in ['full','order','presence','reference','shuffled']:
        if not dev and n!=32768 and arm!='full':continue
        print(json.dumps(dict(sample=sl(c if dev else a,2400,n),tests=tests,width=24,chunk=512,seed=91383,arm=arm,limit=dict(lexical=arm!='presence',depth=3,reach=128,guards=4096,clauses=24,support=n//512,gain=4,literals=0 if arm=='reference' else 48,checks=8000000))),file=f)
