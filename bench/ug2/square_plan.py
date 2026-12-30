import pathlib,sys,json,shutil
d=pathlib.Path(sys.argv[1]);mode=sys.argv[2]
smoke=mode=='dev'
op='pairbench' if mode=='paired' else 'square'
json.dump(dict(spec=[op],model=[op]),open(d/'commands.json','x'))
if mode=='paired':
    shutil.copy2('runs/ports/wires.model',d/'frozen.spec')
else:
    with open(d/'properties.spec','x') as f:
        for i in range(1 if smoke else 16):
            cfg=dict(seed=(11400 if smoke else 1010000)+i,bounds=[1,2,3,7,15,32,63,112,128],n=8,ops=6,max=12)
            print(json.dumps(cfg),file=f)
