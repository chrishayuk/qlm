from checks import *
if not __debug__:raise RuntimeError("assertions required")
seeds=[470030,470211,470452,470688]
root=Path(sys.argv[1]).resolve()
phase=sys.argv[2]
if phase=='train':
    root.mkdir()
    write(root/'plan.json',dict(seeds=seeds,cap=5200000,inputs={p.name:sha(p) for p in here.iterdir() if p.is_file()},binaries={f.name:sha(f) for f in [cli,native]},python=platform.python_version(),revision=subprocess.check_output(['git','-C',here,'rev-parse','HEAD'],text=True).strip()))
elif phase=='test':
    plan=read(root/'plan.json')
    assert plan['inputs']=={p.name:sha(p) for p in here.iterdir() if p.is_file()}
    assert plan['binaries']=={f.name:sha(f) for f in [cli,native]}
    assert plan['seeds']==seeds
    assert read(root/'sealed.json')=={str(s):sha(root/str(s)/'frozen.json') for s in seeds}
else:raise RuntimeError('train or test')
for seed in seeds:
    print(phase,seed,flush=True)
    if phase=='train':(root/str(seed)).mkdir()
    os.chdir(root/str(seed))
    if phase=='train':
        init()
        train(seed,5200000)
    else:
        verify_seal()
        assess(seed)
        for name in ['prior','warm','ambiguous','self']:
            if Path(name).is_dir():edits(name,seed)
        agreement(seed)
        verify_seal()
if phase=='train':write(root/'sealed.json',{str(s):sha(root/str(s)/'frozen.json') for s in seeds})
