"""Aggregate Rust change coverage for the saved transcripts. No policy or model calls."""
import csv, json, statistics as st, collections as co, pathlib as pl
from verify import digest
root=pl.Path('runs/context')
info=json.loads((root/'freeze.json').read_text())
for k,h in info['files'].items():assert digest(root/k)==h
seen=set()
data=co.defaultdict(list)
bounds=(3,12,12,128)
for name in info['specs']:
    for stage in ['eval','replay']:
        out=root/(name+'.'+stage)
        v=json.loads((root/(name+'.'+stage+'.receipt')).read_text())
        assert v['input']==info['fromModels'][name+'.model'] and v['output']==digest(out)
        assert v['status']==0 and v['binary']==info['files']['ug']
    assert digest(root/(name+'.eval'))==digest(root/(name+'.replay'))
    for row,original in zip(open(root/(name+'.eval')),open('runs/quest/'+name+'.model'),strict=True):
        item=json.loads(row)
        assert item['seed']==json.loads(original)['request']['spec']['seed'] and item['seed'] not in seen
        seen.add(item['seed'])
        for r in item['results']:
            for sub in ['all']+(['available'] if item['available'] else []):
                for category,m,n,h in zip(['type','slot','previous','individual'],bounds,item['full'],r['hits'],strict=True):
                    assert 0<=h<=n<=m and n>0
                    data[sub,category,r['method'],r['budget']].append((h/n,h/m,h,n,r['used']))
assert len(seen)==96
with open('tables/context.csv','w') as f:
    w=csv.writer(f)
    w.writerow('sample context method budget n reachable_pct total_pct mean_hit mean_reachable median_reachable mean_queries'.split())
    for key,values in data.items():
        assert len(values)==(96 if key[0]=='all' else 94)
        a,b,c,d,e=zip(*values)
        w.writerow([*key,len(values),*[round(v,4) for v in [100*st.mean(a),100*st.mean(b),st.mean(c),st.mean(d),st.median(d),st.mean(e)]]])
