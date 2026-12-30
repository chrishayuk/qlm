"""Unadjusted intervals on matched seed effects, in percentage points.
t critical would be slightly larger. These are 1.96 standard error descriptive intervals.
"""
from metrics import *
def compare(result,a,b,metric):
    left,right=result[a],result[b]
    seeds=sorted(left.keys()&right.keys())
    delta=[left[s][metric]-right[s][metric] for s in seeds]
    m=st.mean(delta);h=1.96*st.stdev(delta)/math.sqrt(len(delta))
    return [a[0],a[1],a[2],a[3],b[0],b[1],b[2],b[3],metric,len(seeds),round(m,3),round(m-h,3),round(m+h,3),
            sum(x>0 for x in delta),sum(x<0 for x in delta)]
def comparisons(k):
    if k=='confirm':
        for g,l,r in [('path-04-12','primitive','independent'),('path-04-12','primitive','pair_bad'),('path-08-12','atom_forward','primitive'),('path-08-12','mdl_forward','frequency'),('path-08-12','atom_forward','atom_mix'),('dense-08-12','atom_join','atom_maps'),('dense-08-12','atom_maps','atom_forward'),('adapt-04-10','guided_450','plateau_450'),('adapt-06-10','guided_720','plateau_720'),('adapt-06-10','guided_720','refit')]:
            yield (g,'test',l,''),(g,'test',r,''),'right'
        yield ('dense-08-24','test','atom_join',''),('dense-08-12','test','atom_join',''),'exact_trace'
    if k=='ask':
        for g in groups(k):
            for v in ['fresh','wide','edit']:
                for b in (2,4,8):yield (g,'test',v+'_active',b),(g,'test',v+'_random',b),'matched'
    if k=='command':
        for g in groups(k):
            if g.endswith('induction'):
                for r in ['infer_forward','infer_reverse','infer_short','infer_corrupt']:
                    yield (g,'novel','infer',16),(g,'novel',r,16),'hit'
                yield (g,'novel','infer',16),(g,'novel','infer',4),'refs'
    if k=='stream':
        for g in ('exchange-32','cycle-32','masked-32'):
            for l,r in [('short_insert','beam'),('short_insert','insert'),('beam','random')]:yield (g,'long',l,''),(g,'long',r,''),'history'
            if g!='exchange-32':yield (g,'long','reuse',''),(g,'long','misaligned',''),'right'
    if k=='joint':
        g='explicit-3-48-2'
        for b in (3,8,12):
            for r in ('random','aliases','collapse_same','sham'):yield (g,'contrast','active',b),(g,'contrast',r,b),'right'
        for g in groups(k):
            if g.startswith('packed'):
                b=2*int(g.split('-')[1]);yield (g,'contrast','active',b),(g,'contrast','random',b),'certified'
    if k=='flat':
        for b in [2,8,16,32]:
            for m in ('trace','hit','identity'):yield (f'vary-{b}','broken','plain',''),('vary-0','broken','plain',''),m
    if k=='quest':
        for block in range(4):
            g=f'edit-{block}'
            for r in ('random','sensitive','rotate'):yield (g,'ordinary','active',3),(g,'ordinary',r,3),'identity'
            for alt in ['both','either','local']:
                for r in ('active','opposite','diverse'):yield (g,alt,'novel',6),(g,alt,r,6),'empty'
def run(k):
    data=summarize(k)
    with (pl.Path('tables')/(k+'-paired.csv')).open('w') as f:
        w=csv.writer(f)
        w.writerow('group part method budget group2 part2 method2 budget2 metric n delta low high wins losses'.split())
        for a,b,m in comparisons(k):w.writerow(compare(data,a,b,m))
if __name__=='__main__':
    for k in sys.argv[1:]:run(k)
