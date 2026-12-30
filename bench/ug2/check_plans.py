"""Regenerate the frozen input documents into a scratch folder, compare bytes."""
from pathlib import Path
import tempfile,json,subprocess,sys,hashlib
def sha(f):
    with f.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
with tempfile.TemporaryDirectory(prefix='ug2-plans-') as tmp:
    for item in sorted(Path('runs').glob('*/freeze.json')):
        d=item.parent
        if d.name.startswith('pilot') or d.name=='audit':continue
        cfg=json.loads(item.read_text())
        dst=Path(tmp)/d.name;dst.mkdir()
        subprocess.run([sys.executable,str(d/cfg['source']),str(dst),cfg['kind']],timeout=30,check=True)
        expected={'commands.json',*[g+'.spec' for g in cfg['groups']]}
        if expected!={f.name for f in dst.glob('*')}:raise ValueError(d)
        for name in sorted(expected):
            if sha(dst/name)!=cfg['digests'][name]:raise ValueError((d,name))
        print(d.name,cfg['kind'],len(expected)-1,'matched')
