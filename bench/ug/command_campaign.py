"""Measured opaque command study. All learning, data generation and scoring is Rust."""
import pathlib as pl,sys,json
from measured import run,sha,save
root=pl.Path(sys.argv[1])
stage=sys.argv[2]
if stage=='setup':
    groups=[]
    for layout in ['standard','edge','early']:
        for panel,count,variants in [('induction',96,'infer infer_reverse infer_noeq infer_short infer_forward infer_corrupt'),('curriculum',64,'atom mdl mine bad forward noskip'),('deep',32,'infer_long')]:
            group=f'{layout}-{panel}';groups.append(group)
            with (root/(group+'.spec')).open('x') as fd:
                for i in range(count):
                    print(json.dumps(dict(seed=150000+i,n=16,test=32,layout=layout,limit=150000,batch=256,width=8,depth=12,repeat=24,variants=variants.split())),file=fd)
    files=[*root.glob('*.spec'),*root.glob('*.py'),*root.glob('*.md'),*(root/'src').rglob('*.rs'),root/'ug',root/'Cargo.toml',root/'Cargo.lock']
    save(root/'freeze.json',dict(groups=groups,digests={str(f.relative_to(root)):sha(f) for f in files}))
else:
    spec=json.load(open(root/'freeze.json'))
    for k,v in spec['digests'].items():assert sha(root/k)==v,k
    if stage!='train':
        for k,v in json.load(open(root/'models.json')).items():assert sha(root/k)==v
    for g in spec['groups']:
        src,dst,cmd=('spec','model','lex') if stage=='train' else ('model',stage,'read')
        f=root/(g+'.'+dst)
        if f.exists():
            r=json.load(open(str(f)+'.receipt'))
            assert r['output']==sha(f) and r['status']==0
            continue
        run(g,root/(g+'.'+src),f,[cmd])
    if stage=='train':save(root/'models.json',{g+'.model':sha(root/(g+'.model')) for g in spec['groups']})
