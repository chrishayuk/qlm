"""Verify frozen Rust results in place. No model writes. Python 3.11+."""
import csv,hashlib,itertools,json,pathlib,sys
from pathlib import Path
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):
    with p.open() as f:return json.load(f)
def normal(x):
    if isinstance(x,dict):
        out={k:normal(v) for k,v in x.items() if k!='us' and not k.endswith('_us')}
        if 'scene' in x and 'fits' in x and 'index' in x and 'costs' in x:
            assert all(len(v)==3 and type(v[-1]) is int for v in x['index'])
            assert all(type(t) is int for t in x['costs'])
            out['index']=[r[:2] for r in x['index']]
            out['costs']=[None]*len(x['costs'])
        return out
    if isinstance(x,list):return [normal(v) for v in x]
    return x
def compare(a,b):
    with open(a) as f,open(b) as g:
        for i,(v,w) in enumerate(itertools.zip_longest(f,g),1):
            assert normal(json.loads(v))==normal(json.loads(w)),(a,b,i)
    return i
def verify(d):
    plan=read(d/'freeze.json')
    for name,h in plan['digests'].items():assert sha(d/name)==h,(d,name)
    commands=read(d/'commands.json')
    for group in plan['groups']:
        src=d/(group+'.spec')
        n=sum(1 for line in open(src))
        for out in (['model','retrain'] if commands['spec']==commands['model'] else ['model','eval','replay','retrain']):
            path=src.with_suffix('.'+out)
            idx='spec' if out in ('model','retrain') else 'model'
            receipt=read(Path(str(path)+'.receipt'))
            assert receipt['status']==0 and receipt['argv']==commands[idx]
            assert receipt['input']==sha(src.with_suffix('.'+idx))
            assert receipt['binary']==plan['digests']['ug']
            assert sha(path)==receipt['output']
            summary=d/(('models' if out=='model' else out)+'.json')
            if summary.exists():
                assert read(summary)['hashes'][path.name]==receipt['output']
            else:
                assert out=='retrain' and d.name in ['invent','bridge']
                assert read(d/'checked_refit.json')[group+'.model']['retrain']==receipt['output']
            if out in ['replay','retrain']:
                assert compare(path,src.with_suffix('.eval' if out=='replay' else '.model'))==n
            yield [d.name,group,out,n,receipt['utc'],round(receipt['seconds'],4),round(receipt['user'],4),round(receipt['rss']/1048576,3),path.stat().st_size]
if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without python -O')
    for s in Path('corpus/SHA256SUMS').read_text().splitlines():
        h,f=s.split();assert sha(Path(f))==h
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(['study','group','stage','spec_rows','utc','elapsed_s','user_s','peak_MiB','bytes'])
    for d in (sys.argv[1:] or 'revision invent audit2 alias witness ports square power share history words bridge choice novel drift twins grow joint'.split()):
        for row in verify(Path('runs')/d):w.writerow(row)
