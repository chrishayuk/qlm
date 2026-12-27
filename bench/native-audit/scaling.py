from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'native-learner'))
from study import *
if not __debug__:raise RuntimeError('assertions required')
root=Path(sys.argv[1]).resolve()/'470030'
out=Path(sys.argv[2]).resolve()
out.mkdir();os.chdir(out)
def ck(arm):return str(root/arm)
for name,bank,cap in [('opposite',['prior','other'],5200000),('duplicate',['prior','prior'],5200000),('both',['other','prior'],10400000),('reversed',['prior','other'],10400000)]:
    run([native,ck('shell'),ck('probe'),ck('cold.json'),name,'32','4','4',str(cap),str(20*cap),*map(ck,bank)],name+'.fit')
    r=read(name+'.fit')
    print(name,r['fit']['expansions'],r['fit']['work'],r['checkpoint'],flush=True)
    if r['checkpoint']:
        cases0=[z for rows in read(root/'held.json').values() for z in rows]
        x=predict(name,[z['prompt'] for z in cases0],name+'.out')
        hit=reads=0
        for item,z in zip(x,cases0,strict=True):
            if 'distribution' in item:
                d=item['distribution']
                ix=max(range(len(d['log_probs'])),key=d['log_probs'].__getitem__)
                hit+=ix<len(d['vocab']) and d['vocab'][ix]==z['answer']
                reads+=d['evidence']['decisions'][0]['terms']['reads']==[len(z['prompt'].split())-2]
        print(hit,reads,flush=True)
