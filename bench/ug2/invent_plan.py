import sys,json,pathlib
d=pathlib.Path(sys.argv[1])
pilot=sys.argv[2]=='dev'
json.dump(dict(spec=['itrain'],model=['itest']),open(d/'commands.json','x'))
with open(d/'links.spec','x') as f:
    for i in range(3 if pilot else 64):
        s=dict(seed=(9000 if pilot else 410000)+i,depths=[2,3,4],counts=[1,2,4,8,16],
               limit=12000,steps=12,bound=96,sources=4,source_n=8,max_length=7,
               regimes=['iid','long','wide','tight','echo','far'],examples=8 if pilot else 32)
        print(json.dumps(s),file=f)
