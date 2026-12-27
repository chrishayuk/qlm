"""Isolated process driver. Select is given no teacher ID, held answers or family."""
import subprocess,sys,json,hashlib,resource,time,os
from pathlib import Path
exe=Path(sys.argv[1]).resolve()
root=Path(sys.argv[2]).resolve()
root.mkdir()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def trial(dest,cmd,*args):
    start=time.perf_counter()
    p=subprocess.run([exe,cmd,dest,*map(str,args)],capture_output=True,timeout=600,check=True)
    with (root/'jobs.jsonl').open('a') as f:
        print(json.dumps(dict(case=dest.parent.name,command=cmd,args=args,wall=time.perf_counter()-start,maxrss=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,stdout=p.stdout.decode().strip(),stderr=p.stderr.decode())),file=f)
def inventory():
    return {str(f.relative_to(root)):sha(f) for f in root.glob('*/*/*.json') if f.name!='held.json'}
dirs=[]
follow=len(sys.argv)>3 and sys.argv[3]=="open"
for seed in ((495143,601817,727213,832627) if follow else (73031,91307,171119,292143)):
    s=root/str(seed)
    s.mkdir()
    d=s/'generator'
    trial(d,'bank',seed,1000,5000,200000)
    trial(d,'goals',seed+27419,100,3000)
    q=s/'learner'
    q.mkdir()
    for fn in ['library.json','feedback.json']:(q/fn).write_bytes((d/fn).read_bytes())
    if follow:trial(q,'open',seed+94003,4000,165000)
    else:trial(q,'select',seed+94003,33000,1002000)
    dirs.append(s)
    print('sealed selection',seed,flush=True)
seal=inventory()
(root/'seal.json').write_text(json.dumps(seal,sort_keys=True))
for s in dirs:
    check=s/'verify'
    check.mkdir()
    for f in ['selection.json','grown.json','library.json','truth.json','worlds.json']:
        (check/f).write_bytes(((s/('generator' if f in ['truth.json','worlds.json'] else 'learner'))/f).read_bytes())
    trial(check,'assess',100000000)
assert all(sha(root/k)==v for k,v in seal.items())
print('independent assessment complete')
