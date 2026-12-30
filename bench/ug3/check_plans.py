"""Regenerate every JSON input file from the frozen planner, including pilots."""
from verify_bundle import plans,read,sha
from pathlib import Path
import sys,subprocess,tempfile
if not __debug__:raise SystemExit("Run with assertions enabled")
for d in plans():
    spec=read(d/'freeze.json')
    with tempfile.TemporaryDirectory() as folder:
        out=Path(folder)
        subprocess.run([sys.executable,str(d/spec['source']),folder,spec['kind']],check=True,timeout=45)
        for p in out.iterdir():
            assert sha(p)==spec['digests'][p.name],p
        assert sorted(p.stem for p in out.glob('*.spec'))==spec['groups']
    print(d.name,spec['kind'],'identical',flush=True)
