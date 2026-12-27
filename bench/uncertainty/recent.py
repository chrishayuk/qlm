"""Prepare later contiguous text, all lexical indexing and adaptation by Rust."""
import sys,re,subprocess
from pathlib import Path
exe,header,corpus,out=map(lambda x:Path(x).resolve(),sys.argv[1:])
out.mkdir()
for f in sorted(corpus.glob('*.txt')):
    raw=f.read_text().split('*** START OF THE PROJECT GUTENBERG',1)[1].split('\n',1)[1].split('*** END OF THE PROJECT GUTENBERG',1)[0]
    offset=list(re.finditer(r'[^\W\d_]+',raw))[64000].start()
    w=re.findall('[a-z]+',raw[offset:].lower())[:9216]
    assert len(w)==9216
    for kind,n,items in [('word',128,w),('char',64,list('_'.join(w)[:9216]))]:
        d=out/(f.stem+'-'+kind);d.mkdir()
        (d/'source').write_text(' '.join(items))
        print(d.name,flush=True)
        subprocess.run([exe,'recent',header/str(n)/'model',d,d/'source'],timeout=180,check=True)
