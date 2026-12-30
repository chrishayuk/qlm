import pathlib,json,sys
p=pathlib.Path(sys.argv[1]);dev=sys.argv[2]=='dev'
json.dump(dict(spec=['gtrain'],model=['gtest']),open(p/'commands.json','x'))
with open(p/'edits.spec','x') as f:
    pilot=json.loads(open('runs/pilot5/links.model').readline())
    assert pilot['spec']['seed']==9000
    for i in range(3 if dev else 32):
        for tied,unanchored in [(False,False),(True,False),(False,True)]:
            print(json.dumps(dict(seed=(16260 if dev else 1520000)+i,tied=tied,unanchored=unanchored,counts=[2,6,16],limit=20000,depth=6,visits=36,
                examples=12 if dev else 48,expand=8,quota=6,origin=pilot['spec']['seed'],parents=[pilot['ops'][id] for id in pilot['library']['library']])),file=f)
