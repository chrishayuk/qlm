"""Permanent workload driver. Timing, peak child RSS and cold/speculative/flat parity."""
import os,sys,json,subprocess
from pathlib import Path
root,spec,flat=map(Path,sys.argv[1:])
def run(cmd,path):
    with path.open('xb') as out:
        with subprocess.Popen(['perl','-e','alarm 180;exec @ARGV',*cmd],stdout=out) as proc:
            _,code,usage=os.wait4(proc.pid,0)
            proc.returncode=os.waitstatus_to_exitcode(code)
            assert proc.returncode==0
    return json.loads(path.read_bytes()),usage.ru_maxrss
for rep in (1,3):
    for data in sorted((root/'columns').glob('*.json')):
        probe=root/'timing'/f'{rep}-{data.stem}.session'
        p,rss=run([spec,data,'512',str(rep)],probe)
        f,m=run([flat,data,probe,str(rep)],probe.with_suffix('.flat'))
        assert f['probes']==rep*len(p['all'])
        print(json.dumps(dict(workload=data.stem,repeat=rep,session_process_rss=rss,flat_process_rss=m,prep_us=p['prep_us'],**f,**{k:sum(r[k] for r in p['all'])for k in ['probe','cold','probe_ns','cold_ns']})),flush=True)
