import json,pathlib,sys
d=pathlib.Path(sys.argv[1])
pilot=sys.argv[2]=='dev'
json.dump(dict(spec=['strain'],model=['stest']),open(d/'commands.json','x'))
with open(d/'forks.spec','x') as f:
    for i in range(1 if pilot else 24):
        for family in ('one','two','all','either','except','parity'):
            s=dict(world=dict(family=family,size=4,noise=0,seed=(9300 if pilot else 510000)+i),
                   lim=dict(entry=3,step=2,exit=3,radius=3,depth=2,bound=24,proposals=150000,nodes=200000),
                   prior=12,additional=40,prefixes=[1,4,16,64],regimes=['iid','tied','remap'],batch=256,
                   policies=['trust','active','wrong','passive','random','first','last'])
            print(json.dumps(s),file=f)
