"""Use v0.3 native programs on disjoint histories and target worlds."""
from pathlib import Path
import json,sys,subprocess,time,shutil,hashlib
exe,out=map(lambda s:Path(s).resolve(),sys.argv[1:3])
phase=sys.argv[3]
assert phase in ('history','future')
d=out/phase;d.mkdir()
def call(cmd,dest,*args):
    start=time.monotonic()
    p=subprocess.run([exe,cmd,dest,*map(str,args)],capture_output=True,check=True,timeout=240)
    print(json.dumps([cmd,dest.parent.name,args,time.monotonic()-start,p.stdout.decode().strip()]),flush=True)
for seed in ([137111,146285,153741] if phase=='history' else [313901,324771,357991]):
    b=d/str(seed);b.mkdir();gen=b/'generator';s=b/'learner';s.mkdir()
    call('bank',gen,seed,1000,5000,200000)
    call('goals',gen,seed+27419,100,3000)
    for f in ['feedback.json','library.json']:shutil.copy(gen/f,s/f)
    call('select',s,seed+94003,33000,1002000)
    (s/'seal').write_text(hashlib.sha256((s/'selection.json').read_bytes()).hexdigest())
    v=b/'verify';v.mkdir()
    for f in ['worlds.json','truth.json']:shutil.copy(gen/f,v/f)
    for f in ['selection.json','library.json','grown.json']:shutil.copy(s/f,v/f)
    call('assess',v,100000000)
