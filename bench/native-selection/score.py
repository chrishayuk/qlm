"""Independent evaluation using the released CLI. No held word goes to a learner."""
import json, gzip, hashlib, collections, subprocess, sys, random
from pathlib import Path
from run import digest,rows,write,cli,out
def infer(model,req,stem):
    body=''.join(json.dumps(x)+'\n' for x in req).encode()
    def attempt():
        p=subprocess.run([cli,'run',model],input=body,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=90)
        assert p.returncode in (0,1),(model,p.stderr)
        return p.stdout
    first=attempt()
    assert first==attempt(),model
    data=[json.loads(x) for x in first.splitlines()]
    assert len(data)==1+len(req)
    (e/(stem+'.jsonl.gz')).write_bytes(gzip.compress(first,mtime=0))
    return data[1:]
def snapshot():
    for f,h in json.loads((out/'seal.json').read_text()).items(): assert digest(out/f)==h
def summary(model,key):
    y=infer(model,req,key)
    scores={}; cuts=[]; references=[]
    for kind,k in [('first',0),('second',-2),('third',-3)]:
        count=read=fail=0
        for i,(p,o) in enumerate(zip(req,y)):
            if 'distribution' not in o:
                fail+=1
                continue
            d=o['distribution']
            assert d['replay_equal']
            a=p['prompt'].split()
            t=d['evidence']['decisions'][0]['terms']
            b=max(range(len(d['log_probs'])),key=d['log_probs'].__getitem__)
            assert t['word']==b
            count+=int(b<len(d['vocab']) and d['vocab'][b]==a[k])
            read+=t['reads']==[k%len(a)]
            if kind=='second' and i>=64 and i<68:
                for h,v in t['occurrences'][-3:]:
                    references.append((i,h,h in [t['occurrences'][j][0] for j in t['reads']]))
                    cuts.append(dict(**p,edits=[dict(token=h,attached=False),dict(token=h,attached=True)]))
        scores[kind]=[count,read,fail]
    checks=[]
    if cuts:
        z=infer(model,cuts,key+'.cuts')
        for (i,h,needed),o in zip(references,z):
            intact=y[i]['distribution']
            if 'error' in o:
                outcome='missing' if f'Unresolved({h})' in o['error'] else 'other-error'
            else:
                c,u=o['interventions']
                assert c['replay_equal'] and u['replay_equal']
                outcome='stable' if c['log_probs']==intact['log_probs'] else 'changed'
                if u['log_probs']!=intact['log_probs'] or u['identity_links']!=intact['identity_links']:outcome='undo-failed'
            checks.append([i,h,needed,outcome])
        write(e/(key+'.edits'),cuts)
    return dict(scores=scores,cuts=checks)
snapshot()
e=out.parent/'evaluation'
e.mkdir()
req=[dict(prompt=x['prompt'],max_tokens=0,distribution=True) for i,z in enumerate(['distinct','mixed','alias']) for x in rows((2801917 if out.name=="stress" else 905081)+i,[3,4,5,6,7,9,12,16,19,22,25,27,29,30,31,8]*2,'second',z)]
write(e/'panel.json',req)
seen={}
with (e/'results.jsonl').open('w') as logs:
    for f in sorted(out.glob('*/*.fit')):
        j=json.loads(f.read_text())
        def record(method,graph,model,tried,steps,us,task,extra):
            key=None
            if graph is not None:
                key=hashlib.sha256(json.dumps(graph,sort_keys=True).encode()).hexdigest()
                if key not in seen:
                    seen[key]=dict(summary(model,key),model=str(model.relative_to(out)),graph=graph)
                    write(e/'operations.json',seen)
            print(json.dumps(dict(source=str(f.relative_to(out)),seed=int(f.parent.name),test=f.stem,method=method,graph=key,tried=tried,steps=steps,us=us,quality=None if not key else seen[key]['scores'][task],**extra)),file=logs)
        if 'tournament' in j:
            t=j['tournament']
            task=f.stem.split('-')[0]
            for z in t['trials']:
                a=z['hit']
                record(z['method'],a[3] if a else None,f.with_suffix('')/a[2] if a else None,z['tried'],z['steps'],z['us'],task if task!='weak' else 'second',dict(entry=a[0] if a else None,masks=len(t['pass_masks']),screen=t['pool']['screen'],setup_us=t['setup_us'],fit_us=t['policy_us']))
        else:
            r=j['fit']
            record(f.stem,j.get('graph'),f.with_suffix(''),r['expansions'],r['work'],j['us'],'second',dict(schedule=r.get('schedule',{}).get('scores')))
snapshot()
print('Verified',len(seen),'unique graphs')
