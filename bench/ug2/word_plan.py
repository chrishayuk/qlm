import pathlib,sys,json
d=pathlib.Path(sys.argv[1])
dev=sys.argv[2]=='dev'
json.dump(dict(spec=['wtrain'],model=['wtest']),open(d/'commands.json','x'))
def section(book,start,size):return dict(book=book,offset=start,n=size)
a='pride_and_prejudice';b='frankenstein';c='moby_dick'
for offset,n in ([(2000,16384)] if dev else [(2000,65536),(2000,32768),(34768,32768)]):
    spec=dict(learn=section(b if dev else a,offset,n),tests=[section(b,44000,8192)] if dev else [section(a,85000,32768),section(c,8000,65536)],
              width=48,batch=256,block=1024,limits=dict(path=4,compare=3,depth=3,gain=8,branch=128),
              permutations=[613,614,615],substitutions='runs/pilot5/links.model')
    with open(d/('words-%d-%d.spec'%(offset,n)),'x') as f:print(json.dumps(spec),file=f)
