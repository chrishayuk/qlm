"""Matched rebuild only. Check every producer and checkpoint ID before paired comparison."""
import sys,json,hashlib,gzip,re,collections
from pathlib import Path
a,b,binary=map(Path,sys.argv[1:])
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def identity(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def clean(obj):
    if isinstance(obj,dict):return {k:clean(x) for k,x in obj.items() if k!='us' and not k.endswith('_us')}
    if isinstance(obj,list):return list(map(clean,obj))
    return obj
def inventory(p):return {f.relative_to(p) for f in (p/'matched').rglob('*') if f.is_file()}
paths=inventory(a)
assert paths==inventory(b)
old,new=digest(a/'inputs/final-fit'),digest(binary)
pairs={old:new}
def checkpoint(path,engine):
    m=json.loads(path.read_bytes())
    assert m['provenance']['hashes']['engine']==engine
    assert identity({k:x for k,x in m.items() if k not in ('created','checkpoint_id')})==m['checkpoint_id']
    return m['checkpoint_id']
n=0
for p in sorted(paths):
    if p.name=='manifest.json':
        x,y=checkpoint(a/p,old),checkpoint(b/p,new)
        assert pairs.setdefault(x,y)==y
        n+=1
assert n==24
derived={}
def trace(x):
    if isinstance(x,list):
        for t in x:trace(t)
    if isinstance(x,dict):
        d=x.get('derivation')
        if 'model_id' in x and d and d['parent'] in pairs:
            assert identity(d)==x['model_id']
            y=identity(dict(d,parent=pairs[d['parent']]))
            assert derived.setdefault(x['model_id'],y)==y
            x['model_id']=y
        for v in x.values():trace(v)
def change(m):return pairs.get(m.group().decode(),m.group().decode()).encode()
diffs=[];strict=[]
for p in sorted(paths):
    x,y=((r/p).read_bytes() for r in [a,b])
    if p.suffix=='.gz':x,y=gzip.decompress(x),gzip.decompress(y)
    if x==y:continue
    if p.suffix=='.json':
        if clean(json.loads(x))==clean(json.loads(y)):continue
    strict.append(str(p))
    if p.suffix=='.gz':
        o=[json.loads(row)for row in x.splitlines()]
        trace(o)
        equal=json.loads(re.sub(rb'[0-9a-f]{64}',change,json.dumps(o).encode()))==[json.loads(row)for row in y.splitlines()]
    elif p.suffix=='.json':
        equal=clean(json.loads(re.sub(rb'[0-9a-f]{64}',change,x)))==clean(json.loads(y))
    else:equal=False
    if not equal:diffs.append(str(p))
print(json.dumps(dict(original=old,rebuilt=new,files=len(paths),verified_pairs=n,derived=len(derived),strict_differences=len(strict),kinds=collections.Counter(Path(p).suffix for p in strict),unexplained=diffs)))
assert not diffs
