import json,sys,pathlib
d=pathlib.Path(sys.argv[1]);dev=sys.argv[2]=='dev'
json.dump(dict(spec=['dtrain'],model=['dtest']),open(d/'commands.json','x'))
with open(d/'stream.spec','x') as f:
    for i in range(5 if dev else 96):
        print(json.dumps(dict(seed=(12100 if dev else 1150000)+i,prior=12,cal=16,n=96,tests=4,path=6,noise=15,window=8,
            regimes=['clean','noise','switch','mixed','burst'])),file=f)
