"""Paired interventions. The observer executable supplies all answers and wait states."""
import hashlib,itertools,json,struct,subprocess,sys
from pathlib import Path
exe,root,out=[Path(x).resolve() for x in sys.argv[1:4]]
n=int(sys.argv[4]) if len(sys.argv)>4 else 210
assert 1<=n<=210
out.mkdir()
pin=hashlib.sha256(exe.read_bytes()).hexdigest()
source=Path(__file__).resolve().parent.parent/'replay'/'relative-61699'
summary={'cli':0,'cold':0,'refused':0,'strict':0,'identical':0}
def run(tag,edit,text,prior=None,err=None):
    path=(root/(tag+'-'+edit)) if edit else (source/tag)
    cmd=[exe,'--witness','--inspect','4096','1024',path,'24']
    if prior:
        tmp=out/'replay.json'
        tmp.write_text(json.dumps(prior['capture']))
        cmd.append(tmp)
    p=subprocess.run(cmd,input=text.encode(),capture_output=True,timeout=40)
    summary['cli']+=1
    if err:
        assert not p.stdout and p.returncode and err.encode() in p.stderr,(path,text,err,p.stderr)
        summary['refused']+=1
        return
    assert not p.returncode,(path,text,p.stderr)
    if prior:summary['cold']+=1
    return json.loads(p.stdout)
def wait(x):
    s=x['inspection']['status']
    assert s['state']=='waiting'
    demand,=s['demands']
    return demand
def last(x):
    assert x['inspection']['status']['state']=='no_live_wait'
    return x['capture']['prefixes'][-1]
def winner(x):
    vals=struct.unpack('>13d',struct.pack('>13Q',*last(x)['log_bits']))
    assert vals.count(max(vals))==1
    return vals.index(max(vals))
def projection(x):
    # Compare across *different* identities. Both new checkpoint ID and per-prefix
    # witness bind the writing provenance. Within a restoration compare all fields.
    return (x['inspection'],[{k:v for k,v in r.items() if k!='witness'} for r in x['capture']['prefixes']])
def trial(tag,key):
    a,b,c,d,f,g,h=key
    story=f'{b} holds {d} . {a} holds {b} . final {a} holds'
    edited=f'{c} holds {d} . {a} holds {b} . final {a} holds'
    pairs=[(d,f),(b,g),(f,a),(g,c)]
    if tag=='inverse':pairs=[(j,i) for i,j in pairs]
    suffix=[' '.join(p) for p in pairs]
    whole=' '.join([story]+suffix)
    observed=[]
    for edit in ['control','single']:
        first=run(tag,edit,story)
        later=run(tag,edit,suffix[0],first)
        e=wait(first)
        if edit=='single':
            assert e==wait(later)
        elif tag=='one':
            assert last(later)
        else:
            assert wait(later)['address']!=e['address']
        result=run(tag,edit,' '.join(suffix[1:]),later)
        assert result==run(tag,edit,whole)
        observed.append((e,result))
    (u,x),(v,y)=observed
    assert u['address']!=v['address'] and u['occurrence']!=v['occurrence']
    assert run(tag,'restore',whole)==x
    assert projection(run(tag,'',whole))==projection(x)
    run(tag,'strict',story,err='no eligible source')
    strict=run(tag,'first-strict',whole)
    # Absence policy is part of binding identity even on a one-read path.
    # Require that identity difference at every prefix and no other change.
    assert strict['inspection']==y['inspection']
    for before,after in zip(y['capture']['prefixes'],strict['capture']['prefixes'],strict=True):
        assert {k for k in before if before[k]!=after[k]}=={'graph','witness'}
    summary['strict']+=1
    run(tag,'single','',x,err='changed capture contract')
    # Only the first source changes. This removes the second match. Both
    # programs now ask for B, although they still perform different work.
    alt=' '.join([edited]+suffix)
    xx,yy=(run(tag,edit,alt) for edit in ['control','single'])
    assert last(x)['log_bits']!=last(y)['log_bits']
    assert last(y)['log_bits']==last(yy)['log_bits']==last(xx)['log_bits']
    summary['identical']+=1
    if tag in ['serial','reverse','inverse','branch']:
        assert (winner(x),winner(y))==(x['capture']['vocabulary'].index(a),x['capture']['vocabulary'].index(c))
    elif tag=='one':
        assert (winner(x),winner(y))==(5,6)
    elif tag=='join':
        assert (winner(x),winner(y))==(6,9)
    return {'tag':tag,'key':key,'control':u,'edit':v,'wins':list(map(winner,(x,y,xx,yy))),'last':list(map(last,(x,y,xx,yy)))}
abc='ABCDFGH'
with (out/'choices.jsonl').open('x') as log:
    def emit(t,k):
        print(json.dumps(trial(t,k),sort_keys=True,separators=(',',':')),file=log,flush=True)
    for t in ['one','join','branch']:emit(t,abc)
    for i,triple in enumerate(itertools.islice(itertools.permutations(abc,3),n)):
        # Explicitly vary the two query targets B and D and final answer A.
        a,b,d=triple
        c,f,g,h=[x for x in abc if x not in triple]
        for t in ['serial','reverse','inverse']:emit(t,a+b+c+d+f+g+h)
        if i%10==0:print(i+1,summary,flush=True)
assert hashlib.sha256(exe.read_bytes()).hexdigest()==pin
print('PASS',n,summary,pin)
