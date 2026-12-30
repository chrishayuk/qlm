import json,pathlib,sys
d=pathlib.Path(sys.argv[1])
json.dump(dict(spec=['example'],model=['example']),open(d/'commands.json','x'))
with open(d/'case.spec','x') as f:
    for r in open('runs/invent/links.model'):
        if json.loads(r)['spec']['seed'] in [410000,410001,410002]:f.write(r)
