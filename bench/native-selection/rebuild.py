"""Check all rebuilt outputs after validating binary stamps and paired checkpoint references.
Keeps original outputs untouched. See compare.py for the separate strict test.
"""
from pathlib import Path
import sys,hashlib,gzip,json,re,collections
a,b=map(Path,sys.argv[1:])
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def inventory(r):
    return {p.relative_to(r) for d in ['train','evaluation','books','vocab','challenge/stress','challenge/evaluation'] for p in (r/d).rglob('*') if p.is_file() and p.name not in ['seal.json','cost.jsonl']}
def clean(x):
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items() if k!='us' and not k.endswith('_us')}
    if isinstance(x,list):return [clean(i) for i in x]
    return x
def parse(path,raw):
    if path.suffix=='.gz':
        return [json.loads(l) for l in raw.splitlines()]
    if path.name=='results.jsonl' :return [clean(json.loads(l)) for l in raw.splitlines()]
    if path.suffix=='.fit' and raw:return clean(json.loads(raw))
    return raw
def verify_manifest(obj):
    body={k:v for k,v in obj.items() if k not in ('created','checkpoint_id')}
    assert hashlib.sha256(json.dumps(body,sort_keys=True,separators=(',',':')).encode()).hexdigest()==obj['checkpoint_id']
left=inventory(a)
assert left==inventory(b)
original={d:digest(a/bin) for d,bin in [('train','fit'),('vocab','fit3'),('challenge','fit2')]}
rebuilt=digest(b/'fit')
pairs={}
reasons=collections.Counter()
for f in sorted(left):
    if f.name!='manifest.json':continue
    x=json.loads((a/f).read_bytes())
    y=json.loads((b/f).read_bytes())
    verify_manifest(x)
    verify_manifest(y)
    if f.parts[0]=='books':
        assert x==y
        continue
    engine=original[f.parts[0]]
    assert x['provenance']['hashes']['engine']==engine and y['provenance']['hashes']['engine']==rebuilt
    for key,value in [(engine,rebuilt),(x['checkpoint_id'],y['checkpoint_id'])]:
        assert pairs.setdefault(key,value)==value
    reasons[f.parts[0]]+=1
lookup={k.encode():v.encode() for k,v in pairs.items()}
def substitute(m):return lookup.get(m.group(),m.group())
def identity(d):
    return hashlib.sha256(json.dumps(d,sort_keys=True,separators=(',',':')).encode()).hexdigest()
derived={}
def repair(obj):
    if isinstance(obj,list):
        for item in obj:repair(item)
    if isinstance(obj,dict):
        if 'model_id' in obj and obj.get('derivation'):
            derivation=obj['derivation']
            parent=derivation['parent']
            if parent in pairs:
                assert identity(derivation)==obj['model_id']
                new=identity(dict(derivation,parent=pairs[parent]))
                assert derived.setdefault(obj['model_id'],new)==new
                obj['model_id']=new
        for v in obj.values():repair(v)
bad=[];changed=0;added=0
for f in sorted(left):
    raw,other=(gzip.decompress((r/f).read_bytes()) if f.suffix=='.gz' else (r/f).read_bytes() for r in (a,b))
    if parse(f,raw)==parse(f,other):continue
    changed+=1
    if f.suffix=='.gz':
        o=parse(f,raw)
        repair(o)
        raw=b'\n'.join(json.dumps(z,separators=(',',':')).encode() for z in o)
    patched=re.sub(rb'[0-9a-f]{64}',substitute,raw)
    old,new=parse(f,patched),parse(f,other)
    if f.parts[0]=='train' and f.suffix=='.fit' and 'tournament' in old:
        if 'extra' not in old['tournament'] and 'extra' in new['tournament']:
            assert new['tournament'].pop('extra') is None
            added+=1
    if old!=new:bad.append(str(f))
print(json.dumps(dict(original=original,rebuilt=rebuilt,files=len(left),changed=changed,stamps=reasons,added_null_diagnostics=added,derived=len(derived),mapped=len(pairs),mismatches=len(bad),kinds=collections.Counter((Path(e).suffix)for e in bad),examples=bad[:3])))
assert not bad
