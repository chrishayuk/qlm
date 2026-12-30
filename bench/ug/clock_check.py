"""Check observed local speed ratios for the same logical work across reruns.
These are repeated timings of the same inputs, never new scientific samples.
"""
from metrics import *
def packing():
    for g in groups('joint'):
        if not g.startswith('packed'):continue
        reference=None
        for name,folder,stage in [('original','joint','eval'),('replay','joint','replay'),('older','x73/joint','eval'),('reverse','reverse/joint','eval')]:
            if name=='reverse' and not (ROOT/folder/(g+'.evaluate.verified')).exists():continue
            chosen=[r for r in read(folder,g,stage) if r['budget']==0 and r['active'] and r['score']['batch_parity']]
            ids=sorted((r['seed'],r['part'],r['meter']['cells'],r['batch']['tests']) for r in chosen)
            if reference is None:reference=ids
            assert ids==reference and len(ids)==12
            ts=[(r['meter']['ns']/1e9,r['batch']['us']/1e6) for r in chosen]
            yield row('packed',g,name,ts,sum(x[2] for x in ids),sum(x[3] for x in ids))
def local():
    reference=None
    for name,folder in [('original','confirm'),('reverse','reverse/confirm'),('older','x73/confirm')]:
        data=[x for g,m in [('adapt-04-10','guided_450'),('adapt-06-10','guided_720')] for x in read(folder,g,'fit') if x['mode']==m]
        v=[r['evidence'] for r in data]
        ids=sorted((r['spec']['seed'],z['checks'],z['matched_ran'],z['single_ran']) for r,z in zip(data,v))
        if reference is None:reference=ids
        assert ids==[x for x in reference if name!='older' or x[0]%200<4]
        assert all(x['checks']>0 or x['matched_warm']==x['cold_single']==0 for x in v)
        ts=[(x['matched_warm']/1e9,x['cold_single']/1e9) for x in v if x['checks']]
        yield row('probe','adapt',name,ts,sum(x['matched_ran'] for x in v),sum(x['single_ran'] for x in v))
def row(study,panel,name,ts,used,baseline):
    seconds=sum(w for w,c in ts)
    full=sum(c for w,c in ts)
    return [study,panel,name,len(ts),sum(c>w for w,c in ts),used,baseline,round(seconds,6),round(full,6),round(full/seconds,3),round(st.median(c/w for w,c in ts),3)]
if __name__=='__main__':
    with open('tables/clocks.csv','w') as f:
        w=csv.writer(f)
        w.writerow('study panel run observations faster used baseline seconds baseline_seconds ratio median_ratio'.split())
        w.writerows([*local(),*packing()])
