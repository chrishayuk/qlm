"""Rebuild frozen Rust programs in empty folders using only archived source and a local Cargo cache.
Origin paths are never changed. Requires a new destination under the research root.
"""
import pathlib as pl,shutil as sh,tempfile,subprocess as sp,time,sys,json,os
from reproduce import digest,save,run,execute,clean,load
studies=['quest','flat','command','ask','joint','stream','confirm']
stress=['frontier-fixed','fold','revisit']
def build(study,dst,older):
    old=pl.Path('runs')/study
    vendor=pl.Path('runs/transport/vendor' if older else 'vendor')
    freeze=json.load(open(old/'freeze.json'))
    for k,h in freeze['files' if older else 'digests'].items():assert digest(old/k)==h
    dst.mkdir()
    with tempfile.TemporaryDirectory(prefix='ug-clean-') as tmp:
        root=pl.Path(tmp)
        sh.copytree(old/'src',root/'src')
        sh.copytree(vendor,root/'vendor')
        sh.copy(old/'Cargo.lock',root)
        manifest=(old/'Cargo.toml').read_text().replace('path = "../../vendor"','path = "vendor"')
        (root/'Cargo.toml').write_text(manifest)
        before={str(f.relative_to(root)):digest(f) for f in root.rglob('*') if f.is_file()}
        params=['cargo','build','--offline','--release','-j','1','--manifest-path','Cargo.toml']
        if not older:params.append('--locked')
        with (dst/'build.log').open('xb') as log:
            sp.run(params,cwd=root,env={**os.environ,'CARGO_TARGET_DIR':str(root/'target')},timeout=500,stdout=log,stderr=sp.STDOUT,check=True)
        sh.copy(root/'target/release/ug',dst/'ug')
        sh.copy(root/'Cargo.lock',dst)
        sh.copy(root/'Cargo.toml',dst)
        save(dst/'source.json',{'files':before,'binary':digest(dst/'ug'),'locked':digest(dst/'Cargo.lock'),'vendor':str(vendor),'study':study})
        print(time.strftime('%T',time.gmtime()),study,'rebuilt',flush=True)
def audit(root,k,older):
    dst=root/k
    old=pl.Path('runs')/k
    if not older:
        run(root,k,4,dst/'ug')
    else:
        cmd='frontier' if k=='frontier-fixed' else k
        out=dst/'stress.eval'
        execute((dst/'ug').resolve(),[cmd,'forward'],old/'first-four.model',out)
        n=0
        for x,y in zip(load(out),load(old/'stress.eval'),strict=True):
            assert clean(x)==clean(y),(k,n)
            n+=1
        save(dst/'compared.json',dict(records=n,input=digest(old/'first-four.model'),output=digest(out),original=digest(old/'stress.eval')))
        print(time.strftime('%T',time.gmtime()),k,n,'older edition stress records equal',flush=True)
def verify(root):
    for k in [*stress,*studies]:
        d=root/k
        old=pl.Path('runs')/k
        info=json.load(open(d/'source.json'))
        assert info['binary']==digest(d/'ug') and info['locked']==digest(d/'Cargo.lock')
        for filename,h in info['files'].items():
            f=pl.Path(filename)
            p=pl.Path(info['vendor'])/f.relative_to('vendor') if f.parts[0]=='vendor' else (d if filename=='Cargo.toml' else old)/f
            assert digest(p)==h,p
        if k in stress:
            counts=json.load(open(d/'compared.json'))
            assert counts['output']==digest(d/'stress.eval') and counts['input']==digest(old/'first-four.model') and counts['original']==digest(old/'stress.eval')
            a=[clean(r) for r in load(d/'stress.eval')]
            assert len(a)==counts['records'] and a==[clean(r) for r in load(old/'stress.eval')]
            print(k,'supplemental cross-version checks',len(a),flush=True)
        else:
            from reverse_fit import streams
            archive=json.load(open(d/'reproduction.json'))
            assert set(archive)==set(json.load(open(old/'freeze.json'))['groups'])
            for g,meta in archive.items():
                assert meta['binary']==info['binary']
                assert json.load(open(d/(g+'.verified')))==meta
                for ext,h in meta['digests'].items():assert digest(d/(g+'.'+ext))==h
                for ext in meta['counts']:
                    a=streams(d/(g+'.'+ext),ext);b=streams(old/(g+'.'+ext),ext)
                    assert set(a)==set(map(str,meta['seeds'])) and a=={s:b[s] for s in a}
            print(k,'clean source checks',4*len(archive),flush=True)
if __name__=='__main__':
    root=pl.Path(sys.argv[1])
    if sys.argv[2]=='check':verify(root)
    else:
        assert sys.argv[2]=='build'
        root.mkdir()
        for k in [*stress,*studies]:
            build(k,root/k,k in stress)
            audit(root,k,k in stress)
        verify(root)
