"""Input provenance only. No TinyStories fit or evaluation."""
import hashlib,json,sys
from pathlib import Path
base=Path(sys.argv[1])
seen={}
for part in ('train','dev'):
    p=base/(part+'.txt')
    data=p.read_bytes()
    lines=data.decode().splitlines()
    side=Path(str(p)+'.story').read_bytes()
    ids=list(map(int,side.splitlines()))
    assert len(lines)==len(ids) and ids==sorted(ids)
    stories={}
    for i,s in zip(ids,lines):stories.setdefault(i,[]).append(s)
    digests=[hashlib.sha256('\n'.join(seq).encode()).hexdigest() for seq in stories.values()]
    seen[part]=set(digests)
    print(json.dumps(dict(split=part,bytes=len(data),lines=len(lines),stories=len(stories),duplicates=len(stories)-len(set(digests)),sha256=hashlib.sha256(data).hexdigest(),index=hashlib.sha256(side).hexdigest())))
print('shared exact stories',len(seen['train'] & seen['dev']))
