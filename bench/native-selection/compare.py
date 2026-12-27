"""Compare complete replays. Exclude only measured durations in fit records."""
import json,sys,gzip,hashlib
from pathlib import Path
a,b=map(Path,sys.argv[1:])
def clean(x):
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items() if k!='us' and not k.endswith('_us')}
    if isinstance(x,list):return [clean(i) for i in x]
    return x
def read(p):
    if p.suffix=='.fit' and p.stat().st_size:return clean(json.loads(p.read_text()))
    if p.suffix=='.gz':return gzip.decompress(p.read_bytes())
    if p.name=='results.jsonl':return [clean(json.loads(s)) for s in p.read_text().splitlines()]
    return p.read_bytes()
def inventory(root):
    return {p.relative_to(root) for d in ['train','evaluation','books','vocab','challenge/stress','challenge/evaluation']
            for p in (root/d).rglob('*') if p.is_file() and p.name not in ('seal.json','cost.jsonl')}
left,right=inventory(a),inventory(b)
assert left==right,sorted(left^right)[:10]
bad=[]
for p in sorted(left):
    if read(a/p)!=read(b/p):bad.append(str(p))
print(json.dumps(dict(files=len(left),fits=sum(p.suffix=='.fit' for p in left),manifests=sum(p.name=='manifest.json' for p in left),compressed=sum(p.suffix=='.gz' for p in left),mismatches=len(bad),examples=bad[:10])))
assert not bad
