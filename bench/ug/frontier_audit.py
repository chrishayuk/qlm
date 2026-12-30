"""Read-only parity and descriptive summaries of measured Rust execution."""
from metrics import *
from reproduce import clean,digest
root=ROOT/'frontier-fixed'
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
    assert len(data)==396
    assert len(set((x['seed'],x['mode'],x['kind'],x['n']) for x in data))==396
    runs.append(data)
    for r in data:
        assert r['members']==4096
        if r['cells'] is not None:assert r['paths']<=r['cells']==r['tests']<=512
        if r['mode']=='trajectory':
            assert r['cells']==(r['paths'] if r['paths']<=512 else None)
    clock={r['seed']:r['batch_us'] for r in data}
    assert len(clock)==4
    print(stage,'flat',sum(clock.values())/1e6,'s','peak all methods',round(v['rss']/2**20,2),'MiB','wall',round(v['seconds'],3))
    for mode in ['whole','support','trajectory']:
        a=[r for r in data if r['mode']==mode]
        print(mode,'refused',sum(r['cells'] is None for r in a),'scheduled',sum(r['tests'] for r in a),'individual comparisons',sum(r['members'] for r in a if r['cells'] is not None),'s',round(sum(r['us'] for r in a)/1e6,6))
groups=co.defaultdict(list)
for a,b in zip(*runs,strict=True):
    assert clean(a)==clean(b)
    groups[a['kind'],a['n'] if a['kind']!='mixed' else 'all',a['mode']].append((a,b))
with open('tables/frontier.csv','w') as f:
    w=csv.writer(f)
    w.writerow('case prefix method scenes refused mean_values mean_refs mean_paths max_paths mean_cells_completed tests_total nodes_total eval_ms replay_ms'.split())
    for key,pairs in groups.items():
        a,b=zip(*pairs)
        ok=[r for r in a if r['cells'] is not None]
        assert len(a)==(48 if key[0]=='mixed' else 4)
        w.writerow([*key,len(a),len(a)-len(ok),*[round(st.mean(r[k] for r in a),3) for k in ['payloads','refs','paths']],max(r['paths'] for r in a),round(st.mean(r['cells'] for r in ok),3) if ok else '',*[sum(r[k] for r in a) for k in ['tests','nodes']],*[sum(r['us'] for r in v)/1000 for v in [a,b]]])
