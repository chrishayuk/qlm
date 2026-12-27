"""Compare complete semantic outputs from fresh cargo link and independent processes."""
import sys,json,gzip,collections
from pathlib import Path
a,b=map(Path,sys.argv[1:3])
def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items() if k not in ['us','ns','elapsed_ms'] and not k.endswith(('_ns','_us'))}
    if isinstance(x,list):return list(map(clean,x))
    return x
def files(root,group):
    return {f.relative_to(root) for f in (root/group).rglob('*') if f.is_file() and f.name not in ('jobs.jsonl','seal.json','summary.csv')}
def value(p):
    if p.suffix=='.json':return clean(json.loads(p.read_text()))
    if p.suffix=='.gz':return gzip.decompress(p.read_bytes())
    return p.read_bytes()
for group in sys.argv[3:] or ['final','open','language','sliding','matched']:
    paths=files(a,group)
    assert paths and paths==files(b,group),paths^files(b,group)
    kinds=collections.Counter()
    for f in sorted(paths):
        assert value(a/f)==value(b/f),f
        kinds[f.suffix]+=1
    print(group,len(paths),dict(kinds),'equal')
