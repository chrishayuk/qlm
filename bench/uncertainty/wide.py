"""Fresh vocabulary replication. Report aggregate and named-token contributions separately."""
import math,sys,re,json,subprocess
from pathlib import Path
exe,corpus,orig,out=map(lambda x:Path(x).resolve(),sys.argv[1:])
out.mkdir()
def trial(d,n):
    subprocess.run([exe,'recent','direct'+str(n),d,d/'source'],check=True,timeout=300)
def report(d,n):
    r=json.loads((d/'test.json').read_text())
    print(d.name,n,len(r),sum(y<n for y,x in r))
    for k in ['fixed','grow','joint','older','recent','swapped','all']:
        total=-sum(math.log2(x[k][0])for y,x in r)
        named=-sum(math.log2(x[k][0])for y,x in r if y<n)
        print(k,round(total/len(r),6),round(named,3),sum(x[k][1]==y for y,x in r),flush=True)
check=out/'parity';check.mkdir()
ref=orig/'frankenstein-word'
(check/'source').write_bytes((ref/'source').read_bytes())
trial(check,128)
for p in ['fit.json','test.json']:assert (check/p).read_bytes()==(ref/p).read_bytes()
for b in ['moby_dick','pride_and_prejudice']:
    raw=(corpus/(b+'.txt')).read_text().split('*** START OF THE PROJECT GUTENBERG',1)[1].split('\n',1)[1].split('*** END OF THE PROJECT GUTENBERG',1)[0]
    offset=list(re.finditer(r'[^\W\d_]+',raw))[110000].start()
    w=re.findall('[a-z]+',raw[offset:].lower())[:9216]
    for n in [128,512]:
        dest=out/(b+str(n));dest.mkdir()
        (dest/'source').write_text(' '.join(w))
        trial(dest,n);report(dest,n)
