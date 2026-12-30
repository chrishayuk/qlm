import json,pathlib,sys,shutil
d=pathlib.Path(sys.argv[1])
json.dump(dict(spec=['history'],model=['history']),open(d/'commands.json','x'))
for f in pathlib.Path('runs/share').glob('*.model'):
    shutil.copy2(f,d/(f.stem+'.spec'))
