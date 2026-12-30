import sys,json,pathlib
d=pathlib.Path(sys.argv[1])
pilot=sys.argv[2]=='dev'
json.dump(dict(spec=['rtrain'],model=['rtest']),open(d/'commands.json','x'))
for noise in [0,1]:
    with open(d/('d%d.spec'%noise),'x') as f:
        for i in range(3 if pilot else 80):
            for family in ('one','two','all','either','except','parity'):
                spec=dict(world=dict(family=family,size=4,noise=noise,seed=(7900 if pilot else 301000)+i),
                          prior=12,curve=[1,2,4,8,16,32],tests=12 if pilot else 48,shortlist=2048,fixed=6,
                          lim=dict(entry=3,step=2,exit=3,radius=3,depth=2,bound=24,proposals=150000,nodes=200000),
                          arms='frozen reject tier near restore refit forget grow first first_plus minimal budget random'.split(),
                          regimes='iid reordered duplicates long gaps boundary absent relocate'.split())
                print(json.dumps(spec),file=f)
