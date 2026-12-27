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
    if p.returncode not in (expected if isinstance(expected,tuple) else (expected,)):raise RuntimeError((cmd,Path(out+'.stderr').read_text()[-800:]))
def fit(name,docs,bank=(),nodes=4,checks=300000,steps=12,probe='probe',replay=None):
    p=name+'.json'
    write(p,docs)
    run([native,'shell',probe,p,name,'32',str(steps),str(nodes),str(checks),str(checks*20),*([f"--replay={replay}"] if replay else []),*bank],name+'.fit')
    result=read(name+'.fit')
    assert Path(name).exists()==bool(result['checkpoint'])
    print(name,result['checkpoint'] is not None,result['fit']['expansions'],result['us'],flush=True)
def request(prompts):
    return ''.join(json.dumps(dict(prompt=p,max_tokens=0,distribution=True) if isinstance(p,str) else p)+'\n' for p in prompts).encode()
def predict(model,rows,stem):
    data=request(rows)
    run([cli,'run',model],stem,data,expected=(0,1))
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
def chart(seed):
    lengths=[0,1,2,3,4,5,3,2]
    source=list(cases(seed,lengths,1))
    other=list(cases(seed+4,lengths,1))
    for row in other:
        if row['prompt']:row['answer']=row['prompt'].split()[0]
    target=list(cases(seed+1,lengths,2))
    # Independent nonduplicated forms, then repeated forms to break the rank shortcut
    for docs,k in [(source,1),(target,2)]:
        docs[2:6]=list(cases(seed+2*k+77,[2,3,4,5],k,'distinct'))
    # supply a later independently observed repetition, preventing rank from always predicting a form
    for docs,k in [(source,1),(target,2)]:
        z=words(seed+500+k,3)
        a=[z[0],z[1],z[0],z[2]]
        docs.append(dict(prompt=' '.join(a),answer=a[-k]))
    return source,other,target
def panel(seed):
    return {kind:list(cases(seed+55000+i,[2,3,4,5,6,7,8,10,13,17,23,31]*2,2,kind)) for i,kind in enumerate(['distinct','mixed','alias'])}
def seal():
    files=[f for f in sorted(Path('.').glob('**/*')) if f.is_file()]
    write('frozen.json', {str(p):sha(p) for p in files if p.name!='cost.jsonl'})
def train(seed,cap):
    source,other,target=chart(seed)
    for label,docs in [('prior',source),('other',other),('cold',target)]:
        fit(label,docs,steps=4,checks=cap)
    for label,bank in [('warm',['prior']),('wrong',['other']),('pool',['other','prior'])]:
        if all(Path(p).exists() for p in bank):fit(label,target,bank,steps=4,checks=cap)
    if Path("prior").exists():
        # Full previous acquisition allowance again, in addition to the target allowance.
        fit('extended',target,steps=4,checks=2*cap)
    distinct=list(cases(seed+881,[0,1,2,3,4,5],1,'distinct'))
    x,y,z=words(seed+772,3)
    blanks=[{'prompt':' '.join(a)} for a in [[x,y,x],[x,y,y,x,z],[x,x]]]
    fit('ambiguous',distinct,steps=4,checks=1400000)
    for label,teacher in [('self','prior'),('misled','other')]:
        if Path(teacher).is_dir():fit(label,distinct+blanks,replay=teacher,steps=4,checks=1400000)
    fit('samecost',distinct+list(cases(seed+349,[3,5,2],1,'distinct')),steps=4,checks=1400000)
    seal()
def assess(seed):
    held=panel(seed)
    write('held.json',held)
    for name in ['prior','other','cold','warm','wrong','pool','ambiguous','self','misled','extended','allprior','samecost']:
        if not Path(name).is_dir():continue
        prompts=[r['prompt'] for docs in held.values() for r in docs]
        before=predict(name,prompts,name+'.test')
        after=predict(name,prompts,name+'.repeat')
        for index,(x,y) in enumerate(zip(before,after,strict=True)):
            assert x==y,(name,index)
        for kind,docs in held.items():
            ok=via=fail=read_last=source_ok=0
            for row in docs:
                item=before.pop(0)
                if 'error' in item or 'distribution' not in item:
                    fail+=1
                    continue
                d=item['distribution']
                assert d['replay_equal']
                t=d['evidence']['decisions'][0]['terms']
                best=max(range(len(d['log_probs'])),key=d['log_probs'].__getitem__)
                assert t['word']==best
                words0=row['prompt'].split()
                word=d['vocab'][best] if best<len(d['vocab']) else None
                ok+=word==row['answer']
                source_ok+=word==words0[-1]
                via+=t['reads']==[len(words0)-2]
                read_last+=t['reads']==[len(words0)-1]
            with open('evaluation.jsonl','a') as f:
                print(json.dumps(dict(name=name,kind=kind,n=len(docs),hits=ok,read=via,last=read_last,source=source_ok,refused=fail)),file=f)
        assert not before
def verify_seal():
    assert all(sha(p)==h for p,h in read('frozen.json').items() )
