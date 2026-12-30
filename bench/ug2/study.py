"""Orchestrate one isolated research run. All model decisions live in Rust."""
import hashlib, json, os, pathlib as pl, shutil, subprocess, sys, time
root=pl.Path(sys.argv[1])
stage=sys.argv[2]
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(path,obj):
    with open(path,'x') as f:json.dump(obj,f,indent=2,sort_keys=True)
def frozen(files):return {p.name:sha(p) for p in files}
def stamp():return time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
def strip(obj):
    if isinstance(obj,dict):
        out={k:strip(v) for k,v in obj.items() if k!='us' and not k.endswith('_us')}
        if 'scene' in obj and 'fits' in obj and 'index' in obj and 'costs' in obj:
            out['index']=[r[:2] for r in obj['index']]
            out['costs']=[None]*len(obj['costs'])
        return out
    if isinstance(obj,list):return [strip(v) for v in obj]
    return obj
def compare(a,b):
    from itertools import zip_longest
    with open(a) as f,open(b) as g:
        for i,(x,y) in enumerate(zip_longest(f,g)):
            assert strip(json.loads(x))==strip(json.loads(y)),(a,b,i)
def run(source,target,cmd):
    if target.exists():
        r=json.load(open(str(target)+'.receipt'))
        assert r['status']==0 and sha(source)==r['input'] and sha(target)==r['output'] and sha(root/'ug')==r['binary']
        return
    start=time.monotonic()
    when=stamp()
    with open(source,'rb') as src,open(target,'xb') as dst,open(str(target)+'.stderr','xb') as err:
        child=subprocess.Popen([str((root/'ug').absolute()),*cmd],stdin=src,stdout=dst,stderr=err)
        _,status,usage=os.wait4(child.pid,0)
        child.returncode=os.waitstatus_to_exitcode(status)
    rec=dict(status=child.returncode,seconds=time.monotonic()-start,argv=cmd,utc=when,
             user=usage.ru_utime,rss=usage.ru_maxrss,input=sha(source),output=sha(target),binary=sha(root/'ug'))
    write(str(target)+'.receipt',rec)
    print(stamp(),target.name,child.returncode,round(rec['seconds'],2),rec['rss'],flush=True)
    if child.returncode:raise RuntimeError(str(target))
if stage=='init':
    root.mkdir()
    planner=pl.Path(sys.argv[3])
    for f in ['Cargo.toml','Cargo.lock','target/release/ug','study.py',planner,*sys.argv[5:]]:
        shutil.copy2(f,root)
    shutil.copytree('src',root/'src')
    args=[sys.executable,str(root/planner.name),str(root),sys.argv[4]]
    subprocess.run(args,check=True)
    fs=[f for f in root.rglob('*') if f.is_file()]
    groups=sorted(f.stem for f in root.glob('*.spec'))
    assert groups
    write(root/'freeze.json',dict(utc=stamp(),groups=groups,source=planner.name,kind=sys.argv[4],
         digests={str(f.relative_to(root)):sha(f) for f in sorted(fs)}))
    sys.exit()
meta=json.load(open(root/'freeze.json'))
for k,v in meta['digests'].items():assert sha(root/k)==v,k
assert sha(sys.argv[0])==sha(root/'study.py')
groups=meta['groups']
commands=json.load(open(root/'commands.json'))
def manifest(suffix):return frozen([root/(name+'.'+suffix) for name in groups])
if stage in ['eval','replay','retrain']:
    assert manifest('model')==json.load(open(root/'models.json'))['hashes']
for name in groups:
    source='spec' if stage in ['train','retrain'] else 'model'
    target='model' if stage=='train' else stage
    args=commands[source]
    run(root/(name+'.'+source),root/(name+'.'+target),args)
    if stage in ['replay','retrain']:
        compare(root/(name+'.'+target),root/(name+('.eval' if stage=='replay' else '.model')))
if stage=='train':write(root/'models.json',dict(utc=stamp(),hashes=manifest('model')))
else:write(root/(stage+'.json'),dict(utc=stamp(),hashes=manifest(stage)))
