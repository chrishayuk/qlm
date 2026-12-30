"""Secondary analysis of the existing question transcripts, no further queries.
Charge candidate-world predictions. Use the latest scored checkpoint at or below each ceiling.
"""
from metrics import *
def compare():
    for g in groups('ask'):
        outcomes={(r['seed'],r['name'],r['budget']):r for r in read('ask',g)}
        per=co.defaultdict(list)
        for v in read('ask',g,'model'):
            seed=v['cfg']['seed']
            for b in v['ledgers']:
                name=b['name']
                initial=len(b['initial'])
                for rate in [8,12,24]:
                    limit=rate*initial
                    def work(q):
                        return sum(a['compared'] for a in b['steps'][:q])
                    chosen=max(q for q in (0,1,2,4,8,12) if work(q)<=limit)
                    selected=outcomes[seed,name,chosen]
                    per[rate,name].append((selected['used'],work(chosen),100*selected['matched'],100*selected['score']['right']/selected['score']['n']))
        for (rate,name),values in per.items():
            yield [g,rate,name,len(values),*[round(st.mean(t),4) for t in zip(*values)]]
with open('tables/work.csv','w') as f:
    w=csv.writer(f);w.writerow('group predictions_per_initial_member_limit mode seeds labels predictions matched right'.split())
    w.writerows(compare())
