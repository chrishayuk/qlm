"""Corpus curation only."""
import re,sys,hashlib,itertools
from pathlib import Path
b=Path(sys.argv[1])
books={}
for p in sorted((b/'inputs').glob('*.txt')):
    s=p.read_text(encoding='utf-8-sig')
    s=re.split(r'(?m)^\*\*\* START OF .*$',s)[1].split('*** END OF')[0]
    seq=re.findall(r"[^\W\d_]+(?:['’\-][^\W\d_]+)*",s)[2000:6096]
    assert len(seq)==4096
    (b/(p.stem+'.words')).write_text('\n'.join(seq)+'\n')
    print(p.stem,hashlib.sha256(p.read_bytes()).hexdigest(),len(set(seq)),max(len(x.encode()) for x in seq))
    t=[x.lower() for x in seq]
    books[p.stem]=set(zip(*(t[i:] for i in range(10))))
for a,c in itertools.combinations(books,2):print(a,c,len(books[a]&books[c]))
