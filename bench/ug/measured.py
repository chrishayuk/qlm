"""External experiment orchestration and measurement. No prediction or fit in Python."""
import hashlib,json,os,pathlib as pl,resource,subprocess,sys,time
root=pl.Path(sys.argv[1])
stage=sys.argv[2]
def sha(f):
    with open(f,'rb') as fd:return hashlib.file_digest(fd,'sha256').hexdigest()
def save(f,x):
    with open(f,'x') as fd:json.dump(x,fd,sort_keys=True,indent=2)
def plans(smoke):
    common='primitive independent pair_bad forward'
    banks='atom atom_wrong atom_forward atom_maps mdl mdl_wrong mdl_forward mdl_maps frequency'
    dense=banks+' atom_join mdl_join'
    # Keep the search depth constant within a family, independent of hidden length.
    sets=[
     ('loop',8,12,5,3,4,3,'fixed repeat guard',32),
     ('adapt',4,10,8,18,4,1,'frozen refit random_90 fault_90 guided_90 plateau_90 random_450 plateau_450 guided_450 forget_450',80),
     ('adapt',6,10,8,18,4,1,'frozen refit random_180 guided_180 plateau_180 random_720 plateau_720 guided_720 forget_720',80),
     ('path',4,12,8,24,5,2,common+' branch single blind random live sham multiplicity wide',80),
     ('path',8,12,8,24,5,2,common+' wide '+banks+' atom_mix mdl_mix',80),
     ('path',12,12,8,36,5,2,'primitive atom atom_wrong atom_forward mdl mdl_forward mdl_maps frequency',64),
     ('dense',3,12,6,24,3,2,common+' '+dense,64),
     ('dense',5,12,6,24,3,2,common+' '+dense+' atom_mix mdl_mix',80),
     ('dense',8,12,6,24,3,2,'primitive '+dense,80),
    ]
    for h in [5,8]:
        for n in [4,8,24]:
            sets.append(('dense',h,n,6,24,3,2,'atom atom_maps atom_forward atom_join mdl mdl_maps mdl_join',64))
    for n in [2,4,8,24]:
        sets.append(('path',8,n,8,24,5,2,'primitive independent atom atom_forward mdl mdl_maps',64))
    for family,h,n,w,d,x,v,modes,num in sets:
        # Paired seeds for curves. Use separate namespaces by family and length.
        start=(2150 if smoke else 50000)+10000*['loop','path','adapt','dense'].index(family)+h*200
        name=f'{family}-{h:02d}-{n:02d}'
        yield name,[dict(family=family,seed=start+i,hops=h,n=n,width=w,depth=d,bound=24,extra=x,versions=v,
                    test=(6 if smoke else 32),modes=modes.split()) for i in range(1 if smoke else num)]
def run(name,source,target,args):
    started=time.time()
    with open(source,'rb') as src,open(target,'xb') as dst,open(str(target)+'.stderr','xb') as err:
        child=subprocess.Popen([str(root/'ug')]+args,stdin=src,stdout=dst,stderr=err)
        _,status,usage=os.wait4(child.pid,0)
        child.returncode=os.waitstatus_to_exitcode(status)
    v=dict(status=child.returncode,seconds=time.time()-started,user=usage.ru_utime,rss=usage.ru_maxrss,
           input=sha(source),output=sha(target),binary=sha(root/'ug'))
    save(str(target)+'.receipt',v)
    print(time.strftime('%H:%M:%S',time.gmtime()),name,args[0],child.returncode,round(v['seconds'],1),usage.ru_maxrss,flush=True)
    if child.returncode:raise RuntimeError((name,child.returncode))
if __name__!="__main__":pass
elif stage in ('setup','pilot'):
    files=[root/'ug',root/'campaign.py',root/'Cargo.lock',root/'Cargo.toml',*sorted((root/'src').glob('*.rs'))]
    groups=[]
    for name,rows in plans(stage=='pilot'):
        f=root/(name+'.spec')
        with f.open('x') as fd:
            for x in rows:print(json.dumps(x),file=fd)
        files.append(f)
        groups.append(name)
    save(root/'freeze.json',dict(groups=groups,digests={str(f.relative_to(root)):sha(f) for f in files}))
else:
    spec=json.load(open(root/'freeze.json'))
    for k,v in spec['digests'].items():assert sha(root/k)==v,k
    assert sha(sys.argv[0])==sha(root/'campaign.py')
    groups=spec['groups']
    def freeze():
        return {p.name:sha(p) for g in groups for p in [root/(g+'.model'),root/(g+'.fit')]}
    if stage=='train':
        for g in groups:
            f=root/(g+'.model')
            if f.exists():
                r=json.load(open(str(f)+'.receipt'))
                assert r['status']==0 and r['output']==sha(f) and r['binary']==sha(root/'ug')
                continue
            run(g,root/(g+'.spec'),f,['train',str(root/(g+'.fit'))])
        save(root/'models.json',freeze())
    elif stage in ('eval','replay'):
        assert freeze()==json.load(open(root/'models.json'))
        for g in groups:
            f=root/(g+'.'+stage)
            if f.exists():
                r=json.load(open(str(f)+'.receipt'))
                assert r['status']==0 and r['output']==sha(f)
                continue
            run(g,root/(g+'.model'),f,['eval'])
    else:raise ValueError(stage)
