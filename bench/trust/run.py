"""Single-worker launcher. No model decisions."""
import sys,subprocess,resource,json,time
from pathlib import Path
b=Path(sys.argv[1]).resolve()
def call(*args):
    t=time.monotonic()
    s=subprocess.run([b/'trust',args[0],b,*args[1:]],timeout=300,check=True,stdout=subprocess.PIPE)
    print(json.dumps(dict(elapsed=time.monotonic()-t,peak_child_so_far=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,record=json.loads(s.stdout))),flush=True)
if sys.argv[2]=='prepare':
    for split in ('smoke','cal','screen'):call('observe',split,'full')
    call('fit','64','1061','smoke',b/'runs/smoke.jsonl')
elif sys.argv[2]=='qualify':
    for split in ('other_test','other_disjoint_test','test'):call('observe',split,'full')
    for mode in ('cut','reverse'):call('observe','test',mode)
    for a,c in [('test.full','test.reverse'),('other_test.full','other_disjoint_test.full')]:
        assert (b/'graph'/a).read_bytes()==(b/'graph'/c).read_bytes()
    for n in ('64','256','1024','4096','16384'):
        for s in ('1061','2039','4093'):
            if n=='16384' and s!='1061':continue
            call('fit',n,s,'test',b/'runs'/f'{n}-{s}.jsonl')
else:raise ValueError(sys.argv[2])
