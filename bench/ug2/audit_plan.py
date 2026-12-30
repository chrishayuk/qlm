import json,pathlib,sys,shutil
d=pathlib.Path(sys.argv[1])
json.dump(dict(spec=['audit'],model=['audit']),open(d/'commands.json','x'))
for f in pathlib.Path('runs/revision').glob('*.model'):
    shutil.copy2(f,d/(f.stem+'.spec'))
