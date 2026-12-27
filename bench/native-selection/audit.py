"""Post-freeze causal checks and decomposition of full-distribution errors."""
import collections, gzip, json, sys, subprocess, hashlib
from pathlib import Path
cli,root=map(lambda p:Path(p).resolve(),sys.argv[1:])
def read(path):
    return [json.loads(x) for x in gzip.open(path).readlines()[1:]]
def invoke(d,key,req):
    body=''.join(json.dumps(p)+'\n' for p in req).encode()
    def predict():
        r=subprocess.run([cli,'run',key],input=body,cwd=d,stdout=subprocess.PIPE,timeout=45)
        assert r.returncode in (0,1)
        return r.stdout
    data=predict()
    assert data==predict()
    return list(map(json.loads,data.splitlines()[1:]))
for b in sorted((root/'books').iterdir()):
    docs=json.loads((b/'held').read_text())
    counts=collections.Counter()
    for (words,y),r in zip(docs,read(b/'raw.gz'),strict=True):
        d=r['distribution']
        lp=d['log_probs']
        v=d['vocab']
        assert len(lp)==len(v)+1 and v[-1]=='<other>'
        counts['end']+=max(range(len(lp)),key=lp.__getitem__)==len(v)
        w=v[max(range(len(v)-1),key=lp.__getitem__)]
        counts['lexical_correct']+=w==y
        counts['lexical_nonlocal_correct']+=w==y and w not in words
    print(b.name,counts)
    d=root/'vocab'/b.name
    anchor=json.loads((d/'probe.fit').read_text())['fit']['symbols'][0]
    for key in ['same','contrast']:
        prompts=json.loads((d/'held.json').read_text())
        base=read(d/(key+'.gz'))
        tests=[];requests=[]
        for i in [0,1,2,3,32,33,34,35,64,65,66,67]:
            old=base[i]['distribution']
            order=old['evidence']['decisions'][0]['terms']['occurrences']
            for j,(h,sym) in enumerate(order[:2]):
                requests.append(dict(prompt=prompts[i],max_tokens=0,distribution=True,edits=[dict(token=h,attached=False),dict(token=h,attached=True)]))
                tests.append([i,j,h])
        result=invoke(d,key,requests)
        control=collections.Counter()
        for (i,j,h),r in zip(tests,result,strict=True):
            old=base[i]['distribution']
            label='global' if i<32 else ('source' if j==0 else 'other')
            if 'error' in r:
                response='missing' if f'Unresolved({h})' in r['error'] else 'error'
            else:
                a,u=r['interventions']
                assert a['replay_equal'] and u['replay_equal']
                response='stable' if a['log_probs']==old['log_probs'] else 'changed'
                assert u['log_probs']==old['log_probs'] and u['identity_links']==old['identity_links']
            control[label,response]+=1
        (d/(key+'.causal.gz')).write_bytes(gzip.compress(json.dumps([tests,requests,result]).encode(),mtime=0))
        print(b.name,key,control)
