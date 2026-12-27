"""Bound and record each Rust invocation. No model fitting or scoring here."""
from pathlib import Path
import json,resource,subprocess,sys,time
binary,base=map(lambda p:Path(p).resolve(),sys.argv[1:3])
action=sys.argv[3]
def run(label,args,stdout=None):
    t=time.monotonic()
    with (base/(label+'.log')).open('x') as log:
        subprocess.run([binary,*args],stderr=log,stdout=stdout,check=True,timeout=180)
    print(json.dumps(dict(task=label,elapsed=time.monotonic()-t,peak_so_far=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)),flush=True)
def observe(name,mode):
    tag=name+'.'+mode
    run(tag,[base/'header',base/(name+'.words'),base/tag,mode,'4096'])
if action=='train':
    for name in ['frankenstein','moby_dick','pride_and_prejudice']:observe(name,'full')
    with (base/'training.jsonl').open('x') as f:run('dev',['dev',base],f)
elif action=='held':
    modes=['full','none','cheap','fixed','random','cut','reverse']
    for i,name in enumerate(['pg14668','pg15659','pg21','pg6685']):
        for mode in modes[i:]+modes[:i]:observe(name,mode)
        assert (base/(name+'.full')).read_bytes()==(base/(name+'.reverse')).read_bytes()
    with (base/'results.jsonl').open('x') as f:run('evaluate',['eval',base],f)
else:raise ValueError(action)
