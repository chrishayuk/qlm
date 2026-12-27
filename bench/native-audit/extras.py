"""Transplant and falsification controls, after main qualification. Reads checkpoints only."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'native-learner'))
from study import *
import re
if not __debug__:raise RuntimeError('assertions required')
root=Path(sys.argv[1]).resolve()
prev=Path(sys.argv[2]).resolve()
out=Path(sys.argv[3]).resolve()
out.mkdir()
os.chdir(out)
first=root/'470030'
def ck(k):return str(first/k)
def alias(p):
    return p.read_text().split('*** START OF THE PROJECT GUTENBERG',1)[1].split('\n',1)[1].split('*** END OF THE PROJECT GUTENBERG',1)[0]
# Same public prefix lengths as READ. New diagnostic only. No ordinary-text fitting.
for name,pos in [('pride_and_prejudice',67900),('moby_dick',111200),('frankenstein',18800)]:
    src=prev/'corpus'/(name+'.txt')
    seq=[w.lower() for w in re.findall(r'[^\W\d_]+',alias(src))]
    data=[dict(prompt=' '.join(seq[i-24:i]),answer=seq[i])for i in range(pos,pos+128)]
    write(name+'.json',data)
    for arm in ['prior','warm','self']:
        if not Path(ck(arm)).is_dir():continue
        rows=predict(ck(arm),[x['prompt'] for x in data],name+'-'+arm)
        ok=refuse=possible=0
        for row,r in zip(rows,data,strict=True):
            possible+=r['answer'] in r['prompt'].split()
            if 'distribution' not in row:
                refuse+=1;continue
            d=row['distribution']
            assert d['replay_equal']
            ix=max(range(len(d['log_probs'])),key=d['log_probs'].__getitem__)
            ok+=ix<len(d['vocab']) and d['vocab'][ix]==r['answer']
        with open('prose.jsonl','a') as f:print(json.dumps(dict(book=name,start=pos,sha=sha(src),arm=arm,n=len(data),hits=ok,refused=refuse,possible=possible)),file=f)
# Error cases, including explicit contradictory feedback. All are caller-bounded.
def attempt(name,rows,budget,exit,teacher=()):
    write(name+'.json',rows)
    run([native,ck('shell'),ck('probe'),name+'.json',name,'32','4','3',str(budget),str(budget*20),*teacher],name+'.log',expected=exit)
    assert not Path(name).exists()
    if exit==0:assert read(name+'.log')['checkpoint'] is None
p='c f h'
prompt=dict(prompt=p)
attempt('contradiction',[dict(prompt,answer='f'),dict(prompt,answer='h')],50000,0)
attempt('conflicting_replay',[dict(prompt,answer='f'),prompt],50000,0,['--replay='+ck('prior')])
attempt('missing',[prompt],10000,1)
attempt('unseen',[dict(prompt,answer='outside')],10000,1)
attempt('budget',read(first/'prior.json'),1,0)
attempt('oversize',[dict(prompt=' '.join(['a']*33),answer='a')],10000,1)
# Existing outputs cannot be overwritten. Compare the actual file contents.
before=sha(first/'prior/manifest.json')
run([native,ck('shell'),ck('probe'),'budget.json',ck('prior'),'32','4','3','100','2000'],'exists.log',expected=1)
assert before==sha(first/'prior/manifest.json')
# Refit using a path-free, clean instance in the same dependency build.
for arm,imports,teacher in [('prior',[],[]),('warm',[ck('prior')],[]),('self',[],['--replay='+ck('prior')])]:
    if not Path(ck(arm)).exists():continue
    m=read(first/(arm+'.fit'))
    run([native,ck('shell'),ck('probe'),ck(arm+'.json'),arm,*map(str,m['fit']['limits']),*teacher,*imports],arm+'.fit')
    x=read(arm+'.fit')
    assert {k:v for k,v in x.items() if k!='us'}=={k:v for k,v in m.items() if k!='us'}
    test=[x['prompt'] for rows in read(first/'held.json').values() for x in rows]
    y=predict(arm,test,arm+'.again')
    z=predict(ck(arm),test,arm+'.archived')
    assert y==z
    print(arm,x['checkpoint'],'identical',len(test))
