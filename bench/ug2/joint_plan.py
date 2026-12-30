import pathlib,json,sys
p=pathlib.Path(sys.argv[1]);dev=sys.argv[2]=='dev'
json.dump(dict(spec=['jtrain'],model=['jtest']),open(p/'commands.json','x'))
with open(p/'joint.spec','x') as f:
    pilot=json.loads(open('runs/pilot5/links.model').readline())
    assert pilot['spec']['seed']==9000
    for i in range(3 if dev else 40):
        for repeated in [True,False]:
            base=dict(seed=(17420 if dev else 1750000)+i,tied=False,unanchored=True,counts=[2,6,16],limit=60000,depth=5,visits=36,
                examples=8 if dev else 32,expand=8,quota=6,origin=pilot['spec']['seed'],parents=[pilot['ops'][id] for id in pilot['library']['library']])
            print(json.dumps(dict(base=base,repeated=repeated)),file=f)
