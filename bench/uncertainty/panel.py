"""Curate text, separate processes, seal fits, record resources. No model computation."""
import hashlib,sys,re,json,resource,subprocess,time,shutil
from pathlib import Path
exe,headers,corpus,root=[Path(s).resolve() for s in sys.argv[1:5]]
pilot=len(sys.argv)>5
root.mkdir()
books=['frankenstein','moby_dick','pride_and_prejudice']
queue=[]
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def call(arm,cmd,n,path,*rest):
    t=time.monotonic()
    r=subprocess.run([exe,cmd,headers/str(n)/'model',path,*map(str,rest)],timeout=360,capture_output=True)
    stamp=dict(case=arm,cmd=cmd,n=n,seconds=time.monotonic()-t,maxrss=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,code=r.returncode,err=r.stderr.decode(),result=r.stdout.decode().strip())
    with (root/'jobs.jsonl').open('a') as f:print(json.dumps(stamp),file=f)
    print(arm,cmd,round(stamp['seconds'],2),stamp['err'],flush=True)
    r.check_returncode()
def curate(book,kind):
    raw=(corpus/(book+'.txt')).read_text().split('*** START OF THE PROJECT GUTENBERG',1)[1].split('\n',1)[1].split('*** END OF THE PROJECT GUTENBERG',1)[0]
    words=list(re.finditer(r'[^\W\d_]+',raw))
    source=raw[words[3000 if pilot else 25000].start():]
    out=[]
    for line in re.split('[.!?]+',source)[1:]:
        seq=re.findall('[a-z]+',line.lower())
        if kind=='char':seq=list('_'.join(seq))
        if (12 if kind=='char' else 5)<=len(seq)<=(60 if kind=='char' else 40):out.append(' '.join(seq))
    return '\n'.join(out)
def train(arm,n,*args):
    d=root/arm;d.mkdir();g=d/'source';g.mkdir();learn=d/'learn';learn.mkdir()
    if n==16:call(arm,'generate',n,g,*args)
    else:
        (g/'documents').write_text(curate(*args))
        call(arm,'text',n,g,g/'documents',args[-1])
    for f in ['fit.json','memory.json']:shutil.copy(g/f,learn/f)
    call(arm,'fit',n,learn,32)
    queue.append((arm,n))
for kind,n in [('char',64),('word',128)]:
    for book in (books[:1] if pilot else books):train(book+'-'+kind,n,book,kind)
if not pilot:
    for seed in [701977,811991,926011,1062623]:train(str(seed),16,seed)
def seal():return {str(p.relative_to(root)):digest(p)for k in ['source','learn'] for p in root.glob('*/'+k+'/*')}
saved=seal();(root/'seal.json').write_text(json.dumps(saved,sort_keys=True))
for arm,n in queue:
    d=root/arm
    for label in ['test','cross'] if n!=16 and not pilot else ['test']:
        out=d/label;out.mkdir()
        for f in ['test.json','memory.json']:shutil.copy(d/'source'/f,out/f)
        prior=d
        if label=='cross':
            book,kind=arm.rsplit('-',1)
            prior=root/(books[(books.index(book)+1)%3]+'-'+kind)
        shutil.copy(prior/'learn/fitted.json',out/'fitted.json')
        call(arm+'-'+label,'test',n,out,32)
assert saved==seal()
