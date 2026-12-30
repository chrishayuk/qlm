"""Bounded, serial, post-fit replay. Only runs complete groups if time permits.
The archived reverse_fit script remains the authoritative comparator.
"""
import datetime as dt
import pathlib as pl
import json, signal, sys, time, os, subprocess
import reverse_fit as audit
def main():
    root=pl.Path(sys.argv[1])
    deadline=dt.datetime.fromisoformat(sys.argv[2])
    assert deadline.tzinfo is not None
    remaining=lambda:deadline.timestamp()-time.time()
    while not (root/'stream/fit.verified').exists():
        if remaining()<120:return
        time.sleep(5)
    stages=sys.argv[3:]
    assert all((root/k/'fit.verified').exists() for k in stages)
    recent=[2.0]
    def launch(binary,cmd,source,target):
        orig=pl.Path('runs')/target.parent.name/(target.name+'.receipt')
        user=json.loads(orig.read_text())['user']
        allowed=remaining()
        expected=max(1.3,sum(recent[-4:])/len(recent[-4:]))*user
        if allowed<expected*1.4+45:
            print('Limited by elapsed time before',target,flush=True)
            raise SystemExit(0)
        started=time.monotonic()
        with source.open('rb') as f,target.open('xb') as g,pl.Path(str(target)+'.stderr').open('xb') as e:
            child=subprocess.Popen([str(binary),*cmd],stdin=f,stdout=g,stderr=e,
                preexec_fn=lambda:signal.alarm(int(allowed)))
            _,status,r=os.wait4(child.pid,0)
            child.returncode=os.waitstatus_to_exitcode(status)
        audit.save(pl.Path(str(target)+'.receipt'),dict(status=child.returncode,
            input=audit.digest(source),output=audit.digest(target),binary=audit.digest(binary),
            seconds=time.monotonic()-started,user=r.ru_utime,rss=r.ru_maxrss))
        assert child.returncode==0,(cmd,target)
        receipt=json.loads(pl.Path(str(target)+'.receipt').read_text())
        recent.append(receipt['seconds']/max(0.01,user))
    audit.execute=launch
    for stage in stages:audit.run_stage(stage,'evaluate',root)
    print('Completed all comparisons',flush=True)
if __name__=='__main__':main()
