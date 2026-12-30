"""Refit and evaluate from a saved JSONL specification. Run in bundle root."""
import argparse,subprocess,json,pathlib,itertools,time
from verify_bundle import normal
def check(row,expect,cmd,kind):
    then=time.monotonic()
    actual=subprocess.run([str(exe),*cmd],input=row,capture_output=True,timeout=args.timeout)
    if actual.returncode:raise RuntimeError((cmd,actual.returncode,actual.stderr[:2000]))
    a,b=normal(json.loads(actual.stdout)),normal(json.loads(expect))
    if a!=b:raise AssertionError((cmd,kind,'changed deterministic output'))
    print(kind,cmd,round(time.monotonic()-then,3),'seconds OK',flush=True)
    return actual.stdout
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe',default='target/release/ug')
    parser.add_argument('--timeout',type=int,default=600,help='per Rust process in seconds')
    parser.add_argument('--all',action='store_true',help='rerun every row in the named groups')
    parser.add_argument('inputs',nargs='+',help='study/group or study/group:one_based_row')
    args=parser.parse_args()
    exe=pathlib.Path(args.exe).resolve(strict=True)
    for ident in args.inputs:
        rel,_,select=ident.partition(':')
        path=pathlib.Path('runs')/rel
        cmd=json.loads((path.parent/'commands.json').read_text())
        with path.with_suffix('.spec').open('rb') as f,path.with_suffix('.model').open('rb') as g:
            active=cmd['spec']!=cmd['model']
            h=path.with_suffix('.eval').open('rb') if active else None
            count=0
            try:
                for j,(x,y) in enumerate(itertools.zip_longest(f,g),1):
                    z=next(h) if active else None
                    if not args.all and j!=int(select or 1):continue
                    row=check(x,y,cmd['spec'],(rel,j,'fit or assessment'))
                    if active:check(row,z,cmd['model'],(rel,j,'test from fresh fit'))
                    count+=1
                    if not args.all:break
            finally:
                if active:h.close()
            if not count:raise ValueError(ident)
