import json,pathlib,sys,shutil
d=pathlib.Path(sys.argv[1])
json.dump(dict(spec=['alias'],model=['alias']),open(d/'commands.json','x'))
for f in pathlib.Path('runs/invent').glob('*.model'):
    shutil.copy2(f,d/(f.stem+'.spec'))
