"""Audit the report's primary comparisons against freshly regenerated qualification tables."""
from pathlib import Path
import csv,sys
if not __debug__:raise SystemExit('Assertions must be enabled')
count=0;studies=set()
def check(path,where,values):
    global count
    f=Path('tables')/(path+'.csv')
    keys=dict(v.split('=') for v in where.split())
    matches=[r for r in csv.DictReader(f.open()) if all(r[k]==x for k,x in keys.items())]
    assert len(matches)==1,(path,where,len(matches))
    for k,v in (pair.split('=') for pair in values.split()):
        assert matches[0][k]==v,(f,where,k,v,matches[0][k])
        count+=1
    studies.add(f.parent.name)
check('locate/work','fault=single group=signalled arm=all','worlds=217 same=134 local=177 unique=77 possible=217 holding=523 places=2369 screen=1301 probed=3685 ran=8026 cold=75420')
for k,v in zip(['joint','cost','reuse','all','random','twice','oracle'],[9779,9078,8998,11337,8043,10145,11379]):
    check('locate/scores',f'fault=single group=all regime=larger arm={k}',f'n=11520 refs={v}')
for arm,c in [('direct',15167),('learned',15167),('frequency',13608),('shuffled',13933),('random',9625),('literal',9575)]:
    check('meta/scores','regime=new pool=all budget=4 policy='+arm,'correct='+str(c))
check('meta/scores','regime=rotated pool=all budget=4 policy=learned','correct=11200')
check('scale/scores','k=6 labels=10 n=17 len=12 aliases=0 fast=True','states=671844 test_refs=288')
check('scale/scores','k=6 labels=10 n=17 len=24 aliases=10 fast=True','states=98292 ways=1694577218886 test_refs=12')
for training,c in [('fixed',13),('mix',117),('varied',1141),('interior',1135)]:
    check('bind/scores',f'training={training} depth=6 menu=union test=shuffle',f'refs={c} total=1152')
check('weave/scores','depth=6 arm=all test=both','refs=785 alternate_refs=0')
check('weave/scores','depth=6 arm=all test=clean','ablated=0 ablated_n=4800')
check('reify/scores','task=hard arm=bank','fit=39 refs=1560')
check('reify/scores','task=hard arm=coverage','fit=48 trials=14400')
for task,v,w in [('course',96,0),('novel',19,96),('mutate',13,0),('flank',96,0)]:
    for arm,x in [('history',v),('scratch',w)]:check('grow/scores',f'kind={task} pool={arm} stage=3 examples=12',f'exact={x} tasks=96')
check('splice/scores','kind=single bank=all','chosen_exact=64 ordinary_exact=8 random_exact=1 located=56')
check('splice/scores','kind=remove bank=all','chosen_exact=64 located=0')
check('transfer/scores','flank=False extra=0 bank=mixed','hits=1102 right=21')
check('transfer/scores','flank=True extra=8 bank=mixed','hits=3840 right=80')
check('lang/scores','population=mixed test=fresh','full_refs=1536')
check('lang/scores','population=active test=passive','full_refs=0')
for t in ['synthetic','time']:check('hinge/scores',f'population={t} test=fresh','refs=2304 latent=2304 redirect_joint=2304 sham_moved=0')
check('iterate/scores','arm=progress1 regime=combined','refs=1440 latent=1440')
check('iterate/scores','arm=initial regime=combined','refs=383')
check('evolve/scores','population=time revision=6 test=combined arm=ordered','refs=1418 perfect=19')
check('evolve/scores','population=synthetic revision=6 test=fresh arm=ordered','refs=1014')
for k,x,y in [('long',1728,1327),('simple',1711,1417),('symbolic',1131,1471)]:
    for arm,v in [('blind',x),('cold',y)]:check('remap/scores',f'kind={k} arm={arm} labels=16',f'refs={v} total=1728')
check('adapt/scores','kind=cross arm=history','refs=1713 return_refs=907')
check('adapt/scores','kind=noise arm=history','refs=1728 return_refs=857')
check('fuse/scores','regime=both arm=bank','refs=3092 n=3456 perfect=7')
check('fuse/scores','regime=both arm=empty','refs=1983')
for t,v in [('plain',1602),('seven',1602),('mark',245),('symbolic',1412)]:check('stress/scores',f'varied=True regime={t} arm=bank',f'refs={v} n=1728')
check('budget/scores','passes=6 imports=4','both=2829')
check('budget/scores','passes=12 imports=0','both=1882')
check('budget/paired','passes=12 imports=0','wins=23 losses=1')
check('dose/scores','per_family=8 arm=bank','both=1885 n=1152 labels=256')
check('dose/scores','per_family=48 arm=empty','both=1360 n=1152 labels=1536')
check('dose/paired','bank_n=8 empty_n=48','wins=15 losses=0')
for b,h,j,v,x in [('pride_and_prejudice',307,445,303,434),('moby_dick',641,529,701,1160),('frankenstein',150,144,507,823)]:
    check('prose/scores',f'labels=32768 arm=full book={b}',f'hits={h} base_order3={j}')
    for f,k,label in [('scores','hits',v),('base','order1',x)]:
        u=[int(r[k]) for r in csv.DictReader(open('tables/read/'+f+'.csv')) if r['book']==b and r.get('arm','prior')=='prior']
        assert len(u)==4 and sum(u)==label
        count+=1;studies.add('read')
assert len(studies)==21
print(count,'reported counts checked across',len(studies),'qualifications')
print(', '.join(sorted(studies)))
