"""Prepare fixtures, invoke Rust, independently tabulate held CLI outputs."""
import hashlib,random,json,sys,subprocess,os,time,resource,platform
from pathlib import Path
here=Path(__file__).resolve().parent
binpath=Path(os.environ['CARGO_TARGET_DIR'])/'release'
native=binpath/'native-fit'
cli=binpath/'qlm'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,obj):
    with Path(p).open('x') as f:print(json.dumps(obj,sort_keys=True),file=f)
def read(p):return json.loads(Path(p).read_text())
def run(cmd,out,stdin=b'',limit=100,expected=0):
    t=time.monotonic()
    with Path(out).open('xb') as f,Path(out+'.stderr').open('xb') as e:
        p=subprocess.run(cmd,input=stdin,stdout=f,stderr=e,timeout=limit)
    with open('cost.jsonl','a') as f:
        print(json.dumps(dict(output=out,argv=list(map(str,cmd)),status=p.returncode,sha256=sha(out),seconds=time.monotonic()-t,children_maxrss=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)),file=f)
    if p.returncode!=expected:raise RuntimeError((cmd,Path(out+'.stderr').read_text()[-800:]))
def fit(name,docs,bank=(),nodes=4,checks=300000,steps=12,probe='probe'):
    p=name+'.json'
    write(p,docs)
    run([native,'shell',probe,p,name,'32',str(steps),str(nodes),str(checks),str(checks*20),*bank],name+'.fit')
    result=read(name+'.fit')
    assert Path(name).exists()==bool(result['checkpoint'])
    print(name,result['checkpoint'] is not None,result['fit']['expansions'],result['us'],flush=True)
def request(prompts):
    return ''.join(json.dumps(dict(prompt=p,max_tokens=0,distribution=True) if isinstance(p,str) else p)+'\n' for p in prompts).encode()
def predict(model,rows,stem):
    data=request(rows)
    run([cli,'run',model],stem,data)
    raw=[json.loads(x) for x in Path(stem).read_text().splitlines()]
    assert len(raw)==1+len(rows),(len(raw),len(rows))
    return raw[1:]
def words(seed,n):
    r=random.Random(seed)
    return [''.join(r.choice('abcdefghijklmnopqrstuvwxyz') for _ in range(7)) for _ in range(n)]
def cases(seed,lengths,k,kind='mixed'):
    r=random.Random(seed)
    for n in lengths:
        vocab=words(r.getrandbits(64),max(n,2))
        a=[r.choice(vocab) for _ in range(n)] if kind=='mixed' else vocab[:n]
        if kind=='alias' and n>=2:a[-2]=a[-1]
        if kind=='same':a=[vocab[0]]*n
        yield {'prompt':' '.join(a),'answer':a[-k] if n>=k else None}
def init():
    Path('shell.txt').write_text('ux vy\nvy ux\n')
    run([cli,'acquire','shell.txt','shell','shell.ledger','2026-12-27T14:21:30Z','4','32','4096','16000','12','32','16','1024'],'shell.log')
    fit('probe',[],nodes=1,checks=3000,probe='-')
