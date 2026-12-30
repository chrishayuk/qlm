import pathlib as pl,sys,json,hashlib
from measured import run,sha,save
# campaign.py is also used as a module for the measured child process launcher.
root=pl.Path(sys.argv[1])
stage=sys.argv[2]
if stage=='setup':
    groups=[]
    for h,n,num in [(5,2,64),(7,4,64),(8,4,48)]:
        for bank in ('atom','mdl'):
            group=f'{bank}-{h}-{n}';groups.append(group)
            with (root/(group+'.spec')).open('x') as f:
                for i in range(num):
                    print(json.dumps(dict(seed=120000+h*1000+i,hops=h,width=3,n=n,menu=8,labels=12,
                        bank=bank,max_maps=512,max_pairs=350000,chunk=128,repeat=24,source_depth=16,source_width=8,test=48)),file=f)
    src=[*root.glob('*.spec'),*root.glob('*.py'),*root.glob('*.md'),*(root/'src').glob('*.rs'),root/'ug',root/'Cargo.toml',root/'Cargo.lock']
    save(root/'freeze.json',dict(groups=groups,digests={str(f.relative_to(root)):sha(f) for f in src}))
else:
    spec=json.load(open(root/'freeze.json'))
    for k,v in spec['digests'].items():assert sha(root/k)==v,k
    if stage!='train':
        for k,v in json.load(open(root/'models.json')).items():assert sha(root/k)==v
    for g in spec['groups']:
        src,dst,cmd=('spec','model','ask') if stage=='train' else ('model',stage,'audit')
        f=root/(g+'.'+dst)
        if f.exists():
            r=json.load(open(str(f)+'.receipt'))
            assert r['output']==sha(f) and r['status']==0
            continue
        run(g,root/(g+'.'+src),f,[cmd])
    if stage=='train':save(root/'models.json',{g+'.model':sha(root/(g+'.model')) for g in spec['groups']})
