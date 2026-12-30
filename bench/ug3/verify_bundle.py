"""Read-only check of every frozen job, plan, receipt and semantic replay."""
import csv,hashlib,itertools,json,sys
from pathlib import Path
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):
    with p.open() as f:return json.load(f)
def normal(x):
    if isinstance(x,dict):return {k:normal(v) for k,v in x.items() if k!='us' and not k.endswith('_us')}
    if isinstance(x,list):return [normal(v) for v in x]
    return x
def compare(a,b):
    with open(a) as f,open(b) as g:
        for i,(x,y) in enumerate(itertools.zip_longest(f,g),1):
            assert x and y,(a,b,i,'length mismatch')
            assert normal(json.loads(x))==normal(json.loads(y)),(a,b,i)
    return i
def plans():
    return sorted(p.parent for p in Path('runs').glob('*/freeze.json'))
def verify(d):
    plan=read(d/'freeze.json')
    for name,h in plan['digests'].items():assert sha(d/name)==h,(d,name)
    commands=read(d/'commands.json')
    for group in plan['groups']:
        src=d/(group+'.spec')
        n=sum(1 for line in open(src))
        assert n>0
        stages=['model','eval']
        if plan['kind']=='final':stages+=['replay','retrain']
        for out in stages:
            p=src.with_suffix('.'+out)
            idx='spec' if out in ('model','retrain') else 'model'
            receipt=read(Path(str(p)+'.receipt'))
            assert receipt['status']==0 and receipt['argv']==commands[idx]
            assert receipt['input']==sha(src.with_suffix('.'+idx))
            assert receipt['binary']==plan['digests']['ug']
            assert sha(p)==receipt['output']
            assert sum(1 for line in open(p))==n
            assert not Path(str(p)+'.stderr').stat().st_size
            meta=read(d/(('models' if out=='model' else out)+'.json'))
            assert meta['hashes'][p.name]==receipt['output']
            if out in ['replay','retrain']:
                assert compare(p,src.with_suffix('.eval' if out=='replay' else '.model'))==n
            yield [d.name,plan['kind'],group,out,n,receipt['utc'],round(receipt['seconds'],4),round(receipt['user'],4),round(receipt['rss']/1048576,3),p.stat().st_size]
if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without python -O')
    for manifest in [Path('corpus/SHA256SUMS'),Path('SHA256SUMS')]:
        if manifest.exists():
            for line in manifest.read_text().splitlines():
                h,f=line.split('  ',1);assert sha(Path(f))==h,f
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow('study kind group stage spec_rows utc elapsed_s user_s peak_MiB bytes'.split())
    for d in ([Path('runs')/s for s in sys.argv[1:]] or plans()):
        for row in verify(d):w.writerow(row)
