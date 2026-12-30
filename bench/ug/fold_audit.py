"""Verify graph state recombination against explicit reference histories."""
from metrics import *
from reproduce import clean,digest
root=ROOT/'fold'
manifest=json.load(open(root/'freeze.json'))
for k,h in manifest['files'].items():assert digest(root/k)==h
for k,h in manifest['fromModels'].items():assert digest(ROOT/'joint'/k)==h
runs=[]
for stage in ['eval','replay']:
    out=root/('stress.'+stage)
    v=json.load(open(str(out)+'.receipt'))
    assert v['input']==digest(root/'first-four.model') and v['output']==digest(out)
    assert v['status']==0 and v['binary']==manifest['files']['ug']
    data=list(rows(out))
    index={(r['seed'],r['kind'],r['n'],r['mode']):r for r in data}
    assert len(data)==len(index)==564
    for r in data:
        assert r['peak']<=r['limit']
        assert r['total']==(4096 if r['stop'] is None else 0)
        if r['mode']=='wide':assert r['total']==4096
        ref=index[r['seed'],r['kind'],r['n'],'wide']
        if r['total']:assert all(r[k]==ref[k] for k in ['refs','payloads','paths'])
    runs.append(index)
    clock={r['seed']:r['batch_us'] for r in data}
    assert len(clock)==4
    print(stage,'flat',sum(clock.values())/1e6,'s','peak all methods',round(v['rss']/2**20,2),'MiB','total elapsed',round(v['seconds'],3))
    for mode in ['hold','release','wide']:
        a=[r for r in data if r['mode']==mode]
        print(mode,'refused',sum(r['stop'] is not None for r in a),'whole trajectories',sum(r['total'] for r in a),'s',round(sum(r['us'] for r in a)/1e6,6),'checking',round(sum(r['audit_us'] for r in a)/1e6,6))
assert runs[0].keys()==runs[1].keys()
old={(r['seed'],r['kind'],r['n']):r for r in read('frontier-fixed','stress') if r['mode']=='trajectory'}
assert len(old)==132
groups=co.defaultdict(list)
for k,a in runs[0].items():
    b=runs[1][k]
    assert clean(a)==clean(b)
    if a['mode']=='wide' and k[:3] in old:
        assert all(a[j]==old[k[:3]][j] for j in ['refs','payloads','paths'])
    groups[a['kind'],a['n'] if a['kind']!='mixed' else 'all',a['mode']].append((a,b))
with open('tables/fold.csv','w') as f:
    w=csv.writer(f)
    w.writerow('case prefix method scenes refused mean_paths mean_values_completed mean_refs_completed max_states_layer mean_states mean_arcs mean_graph_nodes max_layer_storage_B eval_ms replay_ms'.split())
    for key,pairs in groups.items():
        a,b=zip(*pairs)
        ok=[r for r in a if r['total']]
        assert len(a)==(48 if key[0]=='mixed' else 4)
        def mean(src,k):return round(st.mean(r[k] for r in src),3) if src else ''
        w.writerow([*key,len(a),len(a)-len(ok),mean(a,'paths'),mean(ok,'payloads'),mean(ok,'refs'),max(r['peak'] for r in a),*[mean(a,k) for k in ['states','arcs','nodes']],max(r['bytes'] for r in a),*[sum(r['us'] for r in v)/1000 for v in [a,b]]])
