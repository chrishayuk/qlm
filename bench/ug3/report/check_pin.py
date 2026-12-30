"""Optional local git provenance check. No checkout or network access."""
import sys,subprocess,pathlib,tarfile,io,hashlib,json
base='4e4709dd84454ffc7b2739efc40e960ba3ecd48e'
knot='48b4537ee1825a1fa9531697b785ea0726e22099'
def git(d,*args):
    return subprocess.check_output(['git','-C',d,*args],timeout=30)
def sha(x):return hashlib.sha256(x).hexdigest()
qlm,kn=sys.argv[1:]
for d,commit in [(qlm,base),(kn,knot)]:
    print(git(d,'show','-s','--format=%H %cs %s',commit).decode().strip())
for f in ['AGENTS.md','docs/architecture/README.md','docs/architecture/principles.md']:
    print(f,sha(git(qlm,'show',base+':'+f)))
t=tarfile.open(fileobj=io.BytesIO(git(kn,'archive',knot)),mode='r:')
remote={f.name:sha(t.extractfile(f).read()) for f in t if f.isfile()}
local={str(f.relative_to('vendor')):sha(f.read_bytes()) for f in pathlib.Path('vendor').rglob('*') if f.is_file()}
if remote!=local:
    raise ValueError([k for k in set(local)|set(remote) if local.get(k)!=remote.get(k)][:12])
print('Knotrail archived files verified',len(remote))
print('tree manifest',sha(json.dumps(local,sort_keys=True).encode()))
