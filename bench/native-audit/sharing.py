from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'native-learner'))
from study import *
old=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2]).resolve()
out.mkdir()
os.chdir(out)
seed=910543
write('scope.json',dict(seed=seed,pre=sha(old),post=sha(native),cli=sha(cli)))
init()
data,irrelevant,target=chart(seed)
for name,x in [('A',data),('B',chart(seed+1)[0]),('C',irrelevant)]:fit(name,x,steps=4,checks=5200000)
def identity(name):
    return read(name+'/manifest.json')['config']['occurrence_read']['capability']
assert identity('A')==identity('B')!=identity('C')
assert read('A.fit')['checkpoint']!=read('B.fit')['checkpoint']
for name,bank in [('single',['A']),('double',['A','A']),('two',['A','B']),('control',['A','C'])]:
    fit(name,target,bank,steps=4,checks=5200000)
    r=read(name+'.fit')
    assert r['fit']['imports']==[read(i+'.fit')['checkpoint'] for i in bank]
    if name=='control':assert r['fit']['blocks']==12
    if name in ('two','double'):
        origin=read('single.fit')
        assert identity(name)==identity('single')
        assert r['graph']==origin['graph']
        assert all(r['fit'][k]==origin['fit'][k] for k in ['expansions','work','blocks','queries'])
        assert r['fit']['blocks']==6
    if name in ('double','two'):
        output='old-'+name
        run([old,'shell','probe',name+'.json',output,'32','4','4','5200000','104000000',*bank],output+'.fit')
        print(output,read(output+'.fit')['checkpoint'],flush=True)
seal()
held=[r for v in panel(seed).values() for r in v]
write('held.json',held)
for name in ['single','double','two','control','old-double','old-two']:
    if not Path(name).exists():continue
    rows=predict(name,[r['prompt'] for r in held],name+'.test')
    results=[]
    for x,r in zip(rows,held,strict=True):
        d=x['distribution'];t=d['evidence']['decisions'][0]['terms']
        assert d['replay_equal'] and d['log_probs'][t['word']]==max(d['log_probs'])
        results.append((d['vocab'][t['word']]==r['answer'],t['reads']==[len(r['prompt'].split())-2],t['trace'],d['log_probs'],d['identity_links']))
    if name=='single':original=results
    if name in ('double','two'):assert original==results
    print(name,'held',sum(x[0] for x in results),'read',sum(x[1] for x in results),flush=True)
verify_seal()
