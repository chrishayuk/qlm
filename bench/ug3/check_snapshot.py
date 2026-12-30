"""Read-only comparison against another extracted project, including all frozen artifacts."""
from pathlib import Path
from verify_bundle import sha
import argparse
if not __debug__:raise SystemExit('Assertions required')
p=argparse.ArgumentParser(description=__doc__);p.add_argument('other',type=Path);p.add_argument('--all',action='store_true');a=p.parse_args()
def digest(root):
    return {str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
n=0;total=0
for d in ['src','vendor','dependencies','.cargo','corpus']:
    ours,theirs=digest(Path(d)),digest(a.other/d)
    assert ours==theirs and ours,d
    print(d,len(ours),'identical')
for f in ['Cargo.toml','Cargo.lock','study.py']:
    assert sha(Path(f))==sha(a.other/f),f
for item in sorted(Path('runs').glob('*/freeze.json')):
    d=item.parent
    if not (a.other/d).exists():
        assert not a.all,d
        print(d,'later study')
        continue
    lines=digest(d)
    assert lines==digest(a.other/d),d
    total+=len(lines);n+=1
print(n,'matching directories with',total,'identical frozen files')
