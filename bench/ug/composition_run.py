"""Evaluate only. No combination decisions or model inference in Python."""
from measured import *
support=[root/'ug',root/'COMPOSITION.md',root/'Cargo.lock',root/'Cargo.toml',root/'composition_run.py',root/'measured.py',*(root/'src').rglob('*.rs')]
models=root.parent/'flat'
cases=['vary-'+str(v) for v in (0,2,8,16,32)]
pins=json.loads((models/'models.json').read_text())
current={str(f.relative_to(root)):sha(f) for f in support}
if stage=='seal':
    save(root/'freeze.json',dict(files=current,specs=cases,fromModels=pins))
else:
    assert stage in ('eval','replay')
    assert dict(files=current,specs=cases,fromModels=pins)==json.loads((root/'freeze.json').read_text())
    for name in cases:
        m=models/(name+'.model')
        assert sha(m)==pins[m.name]
        out=root/(name+'.'+stage)
        if out.exists():
            info=json.loads(pl.Path(str(out)+'.receipt').read_text())
            assert info['status']==0 and info['input']==sha(m) and info['output']==sha(out)
        else:run(name,m,out,['combine'])
