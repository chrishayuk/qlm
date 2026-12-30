from metrics import *
from validate import strip
from verify import digest
root=ROOT/'composition'
info=json.loads((root/'freeze.json').read_text())
for k,h in info['files'].items():assert digest(root/k)==h
with open('tables/composition.csv','w') as f:
    w=csv.writer(f);w.writerow('family k groups right trace first without before_after_needed changed linked linked_hits flip alias_first alias_last collisions native retained origin_match origin_conflict med_bytes med_nodes med_us'.split())
    for name in info['specs']:
        data=co.defaultdict(list)
        for stage in ['eval','replay']:
            v=json.loads((root/(name+'.'+stage+'.receipt')).read_text())
            assert v['input']==info['fromModels'][name+'.model'] and v['output']==digest(root/(name+'.'+stage))
            assert v['status']==0 and v['binary']==info['files']['ug']
        for a,b in zip(read('composition',name),read('composition',name,'replay'),strict=True):
            assert strip(a)==strip(b)
            data[a['k']].append(a)
        assert len(data)==3
        for k,v in data.items():
            assert {x for a in v for x in a['seeds']}==set(range(540000,540064))
            assert k*len(v)==64
            rec=[r for a in v for r in a['retention']]
            def score(key,field='hit'):return round(100*sum(a[key][field] for a in v)/sum(a[key]['n'] for a in v),3)
            def old(key,cond=None):
                choices=[r for r in rec if cond is None or r['same']==cond]
                return round(100*sum(r[key] for r in choices)/sum(r['n'] for r in choices),3) if choices else ''
            w.writerow([name,k,len(v),score('full'),score('full','trace'),score('first'),score('without'),
               *[sum(r['edit'][x] for r in v) for x in ['needed','changed']],*[sum(r[x] for r in v) for x in ['linked','linked_hits']],
               score('flip'),score('alias_first'),score('alias_last'),sum(r['collision_count'] for r in v),
               old('old'),old('after'),old('after',True),old('after',False),st.median(a['bytes'] for a in v),*[st.median(a['full'][j] for a in v) for j in ('nodes','us')]])
