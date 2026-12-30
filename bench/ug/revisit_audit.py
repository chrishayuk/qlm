"""Checks recorded witness changes, cold equality and rollback in runs/revisit."""
from metrics import *
from reproduce import clean,digest
root=ROOT/'revisit'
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
    index={(r['seed'],r['kind'],r['position']):r for r in data}
    assert len(data)==len(index)==48
    for r in data:
        assert r['restored']==13
        assert 0<=r['value']<=r['ref']<=r['history']<=4096
        if r['position']==0:assert not r['changed'] and r['history']==0
        if r['kind']=='idle':assert r['history']==0
        if r['first']:assert r['first']>=r['position']
    runs.append(index)
assert runs[0].keys()==runs[1].keys()
groups=co.defaultdict(list)
for k,a in runs[0].items():
    assert clean(a)==clean(runs[1][k])
    groups[k[1:]].append(a)
with open('tables/revisit.csv','w') as f:
    w=csv.writer(f)
    w.writerow('case position seeds assignments changed_histories changed_final_refs changed_values first_state_changed earlier_than_event old_paths_mean new_paths_mean ran_mean nodes_mean restored'.split())
    for key,a in groups.items():
        assert len(a)==4
        w.writerow([*key,len(a),len(a)*4096,*[sum(r[k] for r in a) for k in ['history','ref','value']],
          sum(1 in r['changed'] for r in a),sum(any(i<key[1] for i in r['changed']) for r in a),
          *[st.mean(r[k] for r in a) for k in ['old','new','ran','cold_nodes']],sum(r['restored'] for r in a)])
