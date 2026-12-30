import json,sys,pathlib
d=pathlib.Path(sys.argv[1]);pilot=sys.argv[2]=='dev'
json.dump(dict(spec=['ttrain'],model=['ttest']),open(d/'commands.json','x'))
for mode in ['twins','silent']:
  with open(d/(mode+'.spec'),'x') as f:
    for i in range(2 if pilot else 24):
        s=dict(silent=(mode=='silent'),seed=(14420 if pilot else 1270000)+i,depths=[4],counts=[4,16],steps=12,limit=12000,
            bound=152,sources=4,source_n=12,max_length=7,regimes=['standard','absent','frequent'],examples=8 if pilot else 32)
        print(json.dumps(s),file=f)
