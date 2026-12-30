"""Fresh-process reproduction of frozen Rust studies, either all or initial seeds.
From the experiment root: python3 reproduce.py DESTINATION STUDY COUNT [BINARY].
Pass 0 for all seeds. Read-only originals. The optional binary enables transport tests.
"""
import hashlib,json,itertools,os,pathlib as pl,subprocess,sys,time
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):
    with p.open() as f:
        for row in f:yield json.loads(row)
def save(p,r):
    with p.open('x') as f:json.dump(r,f,indent=2,sort_keys=True)
def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items() if k not in ('matched_warm','cold_single','us','ns','cold_ns') and not k.endswith('_us')}
    if isinstance(x,list):return [clean(v) for v in x]
    return x
def execute(bin,cmd,inp,out):
    start=time.monotonic()
    with inp.open('rb') as f,out.open('xb') as g,out.with_suffix(out.suffix+'.stderr').open('xb') as e:
        child=subprocess.Popen([str(bin),*cmd],stdin=f,stdout=g,stderr=e)
        pid,status,r=os.wait4(child.pid,0)
        child.returncode=os.waitstatus_to_exitcode(status)
    save(pl.Path(str(out)+'.receipt'),dict(status=child.returncode,input=digest(inp),output=digest(out),binary=digest(bin),
        seconds=time.monotonic()-start,user=r.ru_utime,rss=r.ru_maxrss))
    assert child.returncode==0,(cmd,out)
def seed(r):
    if 'request' in r:return r['request']['spec']['seed']
    for k in ['spec','config','cfg']:
        if k in r:return r[k]['seed']
    return r['seed']
def run(dst,study,limit,other=None):
    old=pl.Path('runs')/study
    root=pl.Path(dst)/study
    root.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((old/'freeze.json').read_text())
    for f,h in manifest['digests'].items():assert h==digest(old/f)
    for f,h in json.loads((old/'models.json').read_text()).items():assert h==digest(old/f)
    bin=pl.Path(other).resolve() if other else (old/'ug').resolve()
    data={}
    for name in manifest['groups']:
        def path(s):return root/(name+'.'+s)
        def orig(s):return old/(name+'.'+s)
        assert digest(orig('eval'))==json.loads(orig('eval.receipt').read_text())['output']
        chosen=list(itertools.islice(load(orig('spec')),limit or None))
        keys={seed(r) for r in chosen}
        if path('verified').exists():
            info=json.loads(path('verified').read_text())
            assert info['seeds']==sorted(keys) and info['binary']==digest(bin)
            for f,h in info['digests'].items():assert digest(path(f))==h
            data[name]=info
            continue
        with path('spec').open('x') as f:
            for row in chosen:print(json.dumps(row),file=f)
        train,evaluate={
            'confirm':(['train',str(path('fit'))],['eval']),
            'command':(['lex'],['read']),
            'ask':(['ask'],['audit']),
            'stream':(['sentence'],['readtext']) if name.startswith('language') else (['stream'],['history']),
            'joint':(['compact'],['expand']) if name.startswith('packed') else (['joint'],['contest']),
            'flat':(['flat'],['listen']),
            'quest':(['quest'],['challenge']),
        }[study]
        execute(bin,train,path('spec'),path('model'))
        execute(bin,evaluate,path('model'),path('eval'))
        counts={}
        for ext in (['fit'] if study=='confirm' else [])+['model','eval']:
            n=0
            for a,b in zip((r for r in load(orig(ext)) if seed(r) in keys),load(path(ext)),strict=True):
                x,y=clean(a),clean(b)
                assert x==y,(study,name,ext,n,[k for k in x if x[k]!=y.get(k)])
                n+=1
            assert n>0
            counts[ext]=n
        info=dict(seeds=sorted(keys),binary=digest(bin),counts=counts,digests={ext:digest(path(ext)) for ext in ['spec',*counts]})
        save(path('verified'),info)
        data[name]=info
        print(time.strftime('%T',time.gmtime()),name,counts,flush=True)
    save(root/'reproduction.json',data)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]),*sys.argv[4:])
