"""Orchestration only. The Rust runner fits and assesses graph programs."""
import pathlib as pl,sys,json
from measured import run,sha,save
root=pl.Path(sys.argv[1])
stage=sys.argv[2]
if stage=='setup':
    groups=[]
    for k,n,depth,count in [(3,48,2,96),(3,12,2,48),(3,48,1,32)] + [(k,k*16,2,32 if k==3 else 16) for k in (3,6,9,12)]:
        compact=len(groups)>=3
        g=('packed' if compact else 'explicit')+f'-{k}-{n}-{depth}'
        groups.append(g)
        with (root/(g+'.spec')).open('x') as f:
            for i in range(count):
                seed=(320000 if compact else 280000)+256*i
                print(json.dumps(dict(seed=seed,k=k,n=n,h=4,depth=depth,limit=256,max_models=512 if compact else 256,block=16,
                    menu=12 if compact else 16,labels=2*k if compact else 12,test=2*k if compact else 24,length=10,bound=32,
                    audit_cap=4096 if compact and i<4 else 0)),file=f)
    files=[*root.glob('*.spec'),*root.glob('*.py'),*root.glob('*.md'),*(root/'src').rglob('*.rs'),root/'ug',root/'Cargo.toml',root/'Cargo.lock']
    save(root/'freeze.json',dict(groups=groups,digests={str(f.relative_to(root)):sha(f) for f in files}))
else:
    spec=json.load(open(root/'freeze.json'))
    for k,v in spec['digests'].items():assert sha(root/k)==v,k
    if stage!='train':
        for k,v in json.load(open(root/'models.json')).items():assert sha(root/k)==v
    for g in spec['groups']:
        txt=g.startswith('packed')
        src,dst,cmd=('spec','model','compact' if txt else 'joint') if stage=='train' else ('model',stage,'expand' if txt else 'contest')
        f=root/(g+'.'+dst)
        if f.exists():
            r=json.load(open(str(f)+'.receipt'))
            assert r['output']==sha(f) and r['status']==0
            continue
        run(g,root/(g+'.'+src),f,[cmd])
    if stage=='train':save(root/'models.json',{g+'.model':sha(root/(g+'.model')) for g in spec['groups']})
