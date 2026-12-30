import pathlib,json,sys
root=pathlib.Path(sys.argv[1]);pilot=sys.argv[2]=='dev'
json.dump(dict(spec=['ptrain'],model=['ptest']),open(root/'commands.json','x'))
with open(root/'wires.spec','x') as f:
    for j in range(3 if pilot else 48):
        for law in ['same','dual','triple','derived']:
            cfg=dict(seed=(9800 if pilot else 730000)+j,law=law,prior=6,prefixes=[1,3,6,12],
                     horizon=112,depth=10,chunk=3,budget=125000,test=8 if pilot else 32,
                     source='runs/pilot5/links.model',regimes=['iid','tied','long','remove'])
            print(json.dumps(cfg),file=f)
