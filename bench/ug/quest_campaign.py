"""Orchestration only. The Rust runner fits and assesses graph programs."""
import pathlib as pl,sys,json
from measured import run,sha,save
root=pl.Path(sys.argv[1])
stage=sys.argv[2]
if stage=='setup':
    groups=[]
    for block in range(4):
        g=f'edit-{block}'
        groups.append(g)
        with (root/(g+'.spec')).open('x') as f:
            for i in range(24):
                print(json.dumps(dict(spec=dict(seed=660000+block*24+i,n=32,h=4,breaks=0,test=48,length=10,limit=4096,bound=64,modes=['plain']),cap=32,labels=12)),file=f)
    files=[*root.glob('*.spec'),*root.glob('*.py'),*root.glob('*.md'),*(root/'src').rglob('*.rs'),root/'ug',root/'Cargo.toml',root/'Cargo.lock']
    save(root/'freeze.json',dict(groups=groups,digests={str(f.relative_to(root)):sha(f) for f in files}))
else:
    spec=json.load(open(root/'freeze.json'))
    for k,v in spec['digests'].items():assert sha(root/k)==v,k
    if stage!='train':
        for k,v in json.load(open(root/'models.json')).items():assert sha(root/k)==v
    for g in spec['groups']:
        src,dst,cmd=('spec','model','quest') if stage=='train' else ('model',stage,'challenge')
        f=root/(g+'.'+dst)
        if f.exists():
            r=json.load(open(str(f)+'.receipt'))
            assert r['output']==sha(f) and r['status']==0
            continue
        run(g,root/(g+'.'+src),f,[cmd])
    if stage=='train':save(root/'models.json',{g+'.model':sha(root/(g+'.model')) for g in spec['groups']})
