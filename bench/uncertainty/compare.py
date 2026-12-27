"""Compare semantic outputs, including graph identities and exact distributions."""
from pathlib import Path
import json,sys,hashlib
a,b=map(Path,sys.argv[1:3])
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def norm(x):
    if isinstance(x,dict):return {k:norm(v)for k,v in x.items()if k not in ('us','elapsed_ms') and not k.endswith(('_us','_ns'))}
    if isinstance(x,list):return list(map(norm,x))
    return x
def inventory(base,g):
    return {f.relative_to(base) for f in (base/g).rglob('*')if f.is_file()and f.name not in ('jobs.jsonl','seal')}
for g in sys.argv[3:] or ['main','recent','challenge','diagnostics','wide','probes','allocation']:
    files=inventory(a,g)
    assert files and files==inventory(b,g),files^inventory(b,g)
    normalized=0
    for f in sorted(files):
        if digest(a/f)==digest(b/f):continue
        assert g in ('allocation','probes')and f.suffix=='.json',f
        assert norm(json.loads((a/f).read_text()))==norm(json.loads((b/f).read_text())),f
        normalized+=1
    print(g,len(files),'equal,',normalized,'after timing removal')
