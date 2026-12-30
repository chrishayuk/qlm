"""Repeat every confirmation against a separately built current binary.
Run in the archive root. Creates only a fresh scratch directory for each job.
"""
import argparse, json, subprocess, tempfile, time, os, hashlib
from pathlib import Path
from verify_bundle import compare,plans,normal,sha,read
def semantic(path):
    h=hashlib.sha256()
    with open(path) as f:
        for line in f:
            h.update(json.dumps(normal(json.loads(line)),separators=(',',':'),sort_keys=True,ensure_ascii=True).encode()+b'\n')
    return h.hexdigest()
def run(exe,timeout,select):
    for d in plans():
        entry=read(d/'freeze.json')
        if entry['kind']!='final' or select and d.name not in select:continue
        for group in entry['groups']:
            with tempfile.TemporaryDirectory() as tmp:
                spec=d/(group+'.spec')
                cmd=read(d/'commands.json')
                source=spec
                for stage,mode in [('model','spec'),('eval','model')]:
                    dst=Path(tmp)/stage;expected=d/(group+'.'+stage)
                    t=time.monotonic()
                    with open(source,'rb') as f,open(dst,'xb') as g:
                        subprocess.run([str(exe),*cmd[mode]],stdin=f,stdout=g,timeout=timeout,check=True)
                    seconds=time.monotonic()-t
                    n=compare(expected,dst)
                    assert n==sum(1 for _ in open(spec))
                    proof=dict(study=d.name,group=group,stage=stage,seconds=round(seconds,4),
                       count=n,executable=sha(exe),frozen=sha(expected),spec=sha(spec),normalized=semantic(dst),match=True)
                    print(json.dumps(proof,sort_keys=True),flush=True)
                    source=dst
if __name__=='__main__':
    if not __debug__:raise SystemExit("Assertions are required")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe',default='target/release/ug')
    parser.add_argument('--timeout',type=int,default=900)
    parser.add_argument('studies',nargs='*')
    args=parser.parse_args()
    if set(args.studies)-{d.name for d in plans() if read(d/'freeze.json')['kind']=='final'}:raise ValueError(args.studies)
    run(Path(args.exe).resolve(strict=True),args.timeout,set(args.studies))
