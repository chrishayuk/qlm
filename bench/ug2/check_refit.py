"""Strict deterministic comparison including array entries unrelated to timing."""
import json,hashlib,pathlib,sys,itertools
def normal(x):
    if isinstance(x,dict):
        out={k:normal(v) for k,v in x.items() if k!='us' and not k.endswith('_us')}
        if 'scene' in x and 'fits' in x and 'index' in x and 'costs' in x:
            # invent::Set.index stores (nodes, edges, microseconds).
            # Set.costs is a Vec<u128> of program verification microseconds.
            assert all(len(v)==3 and type(v[-1]) is int for v in x['index'])
            assert all(type(t) is int for t in x['costs'])
            out['index']=[r[:2] for r in x['index']]
            out['costs']=[None]*len(x['costs'])
        return out
    if isinstance(x,list):return [normal(v) for v in x]
    return x
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
for arg in sys.argv[1:]:
    d=pathlib.Path(arg)
    summary={}
    for a in sorted(d.glob('*.model')):
        b=a.with_suffix('.retrain')
        for f in [a,b]:
            record=json.load(open(str(f)+'.receipt'))
            assert record['binary']==digest(d/'ug') and record['status']==0 and digest(f)==record['output']
            assert record['input']==digest(a.with_suffix('.spec'))
        h=hashlib.sha256()
        for i,(v,w) in enumerate(itertools.zip_longest(open(a),open(b))):
            x,y=normal(json.loads(v)),normal(json.loads(w))
            assert x==y,(d,a,i)
            h.update(json.dumps(x,sort_keys=True).encode());h.update(b'\n')
        summary[a.name]=dict(checked=i+1,normalized=h.hexdigest(),model=digest(a),retrain=digest(b))
    print(d,summary)
    (d/'checked_refit.json').write_text(json.dumps(summary,indent=2))
