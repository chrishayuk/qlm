import sys,pathlib,json
d=pathlib.Path(sys.argv[1]);pilot=sys.argv[2]=='dev'
def sl(book,offset,n):return dict(book=book,offset=offset,n=n)
a='pride_and_prejudice';b='frankenstein';c='moby_dick'
json.dump(dict(spec=['btrain'],model=['btest']),open(d/'commands.json','x'))
control=dict(seed=9600 if pilot else 630000,depths=[2,3,4],counts=[2,4,8,16],
               limit=12000,steps=12,bound=96,sources=0,source_n=0,max_length=7,
               regimes=['iid','long','echo'],examples=12 if pilot else 32)
cfg=dict(learn=sl(b,2000,4096) if pilot else sl(a,2000,65536),
         tests=[sl(b,44000,2048)] if pilot else [sl(a,71000,8192),sl(c,116000,32768),sl(b,56000,16384)],
         width=24,batch=256,prefixes=[1024,2048,4096] if pilot else [4096,8192,16384,32768,65536],
         seed=15610 if pilot else 136501,targets=2 if pilot else 48,control=control)
with open(d/'span.spec','x') as f:print(json.dumps(cfg),file=f)
