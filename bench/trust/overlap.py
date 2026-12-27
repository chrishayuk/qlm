import sys
from pathlib import Path
out=Path(sys.argv[1])
def read(f):
    with (out/(f+'.txt')).open()as stream:
        for line in stream:yield line.split()
def spans(w,n):return zip(*(w[i:]for i in range(n)))
for n in (10,32,64):
    test=[list(spans(s,n))for s in read('test')]
    keys=set(k for doc in test for k in doc)
    seen=set()
    for name in ['pool','cal','screen']:
        for w in read(name):seen.update(k for k in spans(w,n)if k in keys)
    print(n,len(keys),len(seen),sum(any(k in seen for k in doc)for doc in test))
    if n==10:(out/'overlap').write_text(''.join(''.join(str(int(k in seen))for k in doc[-48:])+'\n' for doc in test))
