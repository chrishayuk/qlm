"""Regenerate qualification tables from sealed records in new directories."""
from verify_bundle import sha,read,plans
from pathlib import Path
import tempfile,sys,subprocess
if not __debug__:raise SystemExit("Assertions required")
for d in plans():
    cfg=read(d/'freeze.json')
    if cfg['kind']!='final':continue
    script=cfg['source'].replace('_plan.py','_table.py')
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp);expected=Path('tables')/d.name
        subprocess.run([sys.executable,script,str(d),str(tmp)],check=True,timeout=120)
        actual={p.name:sha(p) for p in tmp.glob('*.csv')}
        assert actual and actual=={p.name:sha(p) for p in expected.glob('*.csv')},d.name
        print(d.name,len(actual),'identical',flush=True)
