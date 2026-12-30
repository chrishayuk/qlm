import json,sys,pathlib
d=pathlib.Path(sys.argv[1]);pilot=sys.argv[2]=='dev'
json.dump(dict(spec=['ntrain'],model=['ntest']),open(d/'commands.json','x'))
with open(d/'filters.spec','x') as f:
    for i in range(1 if pilot else 40):
        s=dict(seed=(10920 if pilot else 941000)+i,depths=[4],counts=[4,16],limit=12000,
               steps=12,bound=96,sources=4,source_n=8,max_length=7,regimes=['long','echo','iid'],examples=8 if pilot else 32)
        print(json.dumps(s),file=f)
