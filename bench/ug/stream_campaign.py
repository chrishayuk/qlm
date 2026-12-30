"""Orchestration only. The Rust runner fits and assesses graph programs."""
import pathlib as pl,sys,json
from measured import run,sha,save
root=pl.Path(sys.argv[1])
stage=sys.argv[2]
if stage=='setup':
    groups=[]
    for part in ['merge','exchange','cycle','masked','language']:
        for n,count in [(32,64),(12,32),(64,32)]:
            if part in ('language','merge') and n!=32:continue
            modes=['constant','greedy','random','beam','distinct','insert','vary','short','short_insert']
            if part in ('cycle','masked'):modes+=['reuse','misaligned']
            if n!=32:modes=['beam','short','short_insert']
            if part=='language':modes=['beam']
            group=f'{part}-{n}';groups.append(group)
            with (root/(group+'.spec')).open('x') as f:
                for i in range(count):
                    print(json.dumps(dict(seed=220000+i,family=part,n=n,test=64,events=6,positions=6,depth=3,width=6,batch=128,bound=48,length=32,modes=modes)),file=f)
    files=[*root.glob('*.spec'),*root.glob('*.py'),*root.glob('*.md'),*(root/'src').rglob('*.rs'),root/'ug',root/'Cargo.toml',root/'Cargo.lock']
    save(root/'freeze.json',dict(groups=groups,digests={str(f.relative_to(root)):sha(f) for f in files}))
else:
    spec=json.load(open(root/'freeze.json'))
    for k,v in spec['digests'].items():assert sha(root/k)==v,k
    if stage!='train':
        for k,v in json.load(open(root/'models.json')).items():assert sha(root/k)==v
    for g in spec['groups']:
        txt=g.startswith('language')
        src,dst,cmd=('spec','model','sentence' if txt else 'stream') if stage=='train' else ('model',stage,'readtext' if txt else 'history')
        f=root/(g+'.'+dst)
        if f.exists():
            r=json.load(open(str(f)+'.receipt'))
            assert r['output']==sha(f) and r['status']==0
            continue
        run(g,root/(g+'.'+src),f,[cmd])
    if stage=='train':save(root/'models.json',{g+'.model':sha(root/(g+'.model')) for g in spec['groups']})
