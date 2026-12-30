"""Cross-check selected report claims against the machine-readable tables.
These are regression assertions on previously reported observations, never model inputs.
"""
import csv,math
from pathlib import Path
from functools import cache
@cache
def data(name):return list(csv.DictReader((Path('tables')/f'{name}.csv').open()))
def row(name,**key):
    result=[r for r in data(name) if all(r[k]==str(v) for k,v in key.items())]
    assert len(result)==1,(name,key,len(result))
    return result[0]
def equal(value,expected):
    assert math.isclose(float(value),expected,abs_tol=0.0001),(value,expected)
def metric(name,group,part,mode,k,expected,budget=''):
    q=row(name,group=group,part=part,mode=mode,budget=budget,metric=k)
    equal(q['mean'],expected)
metric('confirm','dense-08-12','fit','atom_join','perfect',100)
metric('confirm','dense-08-12','test','atom_join','right',66.1328125)
metric('confirm','dense-08-12','test','atom_join','exact_trace',13.75)
for mode,n in [('fresh_active',47),('fresh_random',9),('edit_active',3)]:
    metric('ask','atom-8-4','test',mode,'exact_trace',100*n/48,12)
for k,v in [('cue_alt',2305),('via_alt',2305),('sham',3072),('coincide',761),('via_remove',3072)]:
    metric('command','standard-induction','audit','infer',k,100*v/3072,16)
for mode,n in [('beam',20.3125),('short',98.4375)]:
    metric('stream','cycle-32','long',mode,'history',n)
metric('joint','explicit-3-48-2','contrast','collapse_same','empty',100*87/96,12)
for d,n in [(0,9),(2,30),(8,59),(16,64),(32,64)]:
    metric('flat',f'vary-{d}','paired','plain','hit',100)
    metric('flat',f'vary-{d}','paired','plain','identity',n*100/64)
    equal(row('equality',source='flat',group='vary-'+str(d))['whole_histories'],n)
for m,n in [('active',94),('random',21)]:
    equal(row('questions',law='ordinary',method=m,budget=3)['identity'],100*n/96)
    equal(row('equality',source='quest',method=m)['whole_histories'],n)
for m,n in [('active',0),('novel',95)]:
    equal(row('questions',law='local',method=m,budget=6)['empty'],100*n/96)
r=row('composition',family='vary-16',k=8)
for k,v in [('right',100),('trace',100),('groups',8),('linked',318),('linked_hits',318),('changed',63),('origin_conflict',45.455)]:equal(r[k],v)
for mode,peak in [('alias',2),('adjacent',2),('echo',4096)]:
    r=row('fold',case=mode,prefix=12,method='wide')
    for k,v in [('mean_paths',4096),('max_states_layer',peak),('mean_values_completed',1),('mean_refs_completed',2)]:equal(r[k],v)
r=row('revisit',case='alias',position=6)
for k,v in [('changed_histories',9216),('changed_final_refs',0),('changed_values',0)]:equal(r[k],v)
for run in ['original','reverse']:
    q=row('clocks',study='probe',run=run)
    equal(q['used'],5067);equal(q['baseline'],31428)
for k,n in [('specs',3440),('models',14032),('rows',142192)]:
    assert sum(int(r[k]) for r in data('resources'))==n
print('Selected acquisition, credit, causal, retention and execution claims agree with the tables.')
