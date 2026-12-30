"""Orchestration only. The Rust runner fits and assesses graph programs."""
import pathlib as pl,sys,json
from measured import run,sha,save
root=pl.Path(sys.argv[1])
stage=sys.argv[2]
if stage=='setup':
    groups=[]
    for q in [0,2,8,16,32]:
        for control in ([False,True] if q in (0,8,32) else [False]):
            g=('cost' if control else 'vary')+f'-{q}'
            groups.append(g)
            with (root/(g+'.spec')).open('x') as f:
                for i in range(16 if control else 64):
                    modes=['plain','all'] if control else ['plain','reverse']+(['narrow'] if q in (0,8,32) else [])
                    print(json.dumps(dict(seed=540000+i,n=32,h=4,breaks=q,test=48,length=10,limit=4096,bound=64,modes=modes)),file=f)
    files=[*root.glob('*.spec'),*root.glob('*.py'),*root.glob('*.md'),*(root/'src').rglob('*.rs'),root/'ug',root/'Cargo.toml',root/'Cargo.lock']
    save(root/'freeze.json',dict(groups=groups,digests={str(f.relative_to(root)):sha(f) for f in files}))
else:
    spec=json.load(open(root/'freeze.json'))
    for k,v in spec['digests'].items():assert sha(root/k)==v,k
    if stage!='train':
        for k,v in json.load(open(root/'models.json')).items():assert sha(root/k)==v
    for g in spec['groups']:
        src,dst,cmd=('spec','model','flat') if stage=='train' else ('model',stage,'listen')
        f=root/(g+'.'+dst)
        if f.exists():
            r=json.load(open(str(f)+'.receipt'))
            assert r['output']==sha(f) and r['status']==0
            continue
        run(g,root/(g+'.'+src),f,[cmd])
    if stage=='train':save(root/'models.json',{g+'.model':sha(root/(g+'.model')) for g in spec['groups']})
