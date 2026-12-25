"""Check later admission separately from sensitivity of the immediate wait."""
from pathlib import Path
import sys,subprocess,json
exe,models=map(Path,sys.argv[1:])
def check(tag,obs,error=None):
    args=[exe,'--witness','--inspect','4096','1024',models/('serial-'+tag),'24']
    p=subprocess.run(args,input=obs.encode(),capture_output=True,timeout=30)
    if error:
        assert p.returncode and not p.stdout and error in p.stderr.decode(),(obs,p.stderr)
        return
    assert not p.returncode,p.stderr
    return json.loads(p.stdout)
story="B holds D . A holds B . final A holds "
def row(extra):
    x=check('single',story+extra)
    assert x['inspection']['status']['state']=='no_live_wait'
    return x['capture']['prefixes'][-1]['log_bits']
assert row('B G G C')==row('D F B G G C')==row('D H B G G C')==row('D F B G F A G C')
check('single',story+'D H B G F A G C','no eligible key')
check('single',story+'D G B G G C','multiple eligible keys')
fixed=check('strict','B holds B . A holds B . final A holds')
assert fixed['inspection']['status']['state']=='waiting'
check('strict','B holds A . A holds B . final A holds','Work')
print('PASS 8 controls')
