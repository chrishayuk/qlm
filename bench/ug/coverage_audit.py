"""Count structural witnesses from the Rust verifier and evaluate already saved choices."""
from metrics import *
def analyze():
    src=ROOT/'coverage'
    seen=set()
    records=co.defaultdict(list)
    witnesses=co.Counter()
    laws=co.Counter()
    for g in groups('quest'):
        for a,b,c in zip(read('quest',g,'model'),rows(src/(g+'.audit')),rows(src/(g+'.replay')),strict=True):
            assert b==c and a['request']['spec']['seed']==b['seed'] and b['seed'] not in seen
            seen.add(b['seed'])
            assert b['retained']==min(a['selected'],a['request']['cap'])
            witnesses[tuple(b[k] for k in ('retained','binary','closed','balanced','orthogonal','partitions'))]+=1
            info={d['law']:d for d in b['audit']}
            for key,d in info.items():laws[key,sum(m==0 for m in d['misses'])]+=1
            for branch in a['branches']:
                key=branch['oracle'];d=info[key];hist=branch['events']
                for budget in [0,3,4,6,8,12]:
                    live=hist[min(len(hist),budget)-1]['live'] if budget and hist else list(range(b['retained']))
                    if not live:
                        records[key,branch['method'],budget].append([1,0,0,0,0,0,0,0])
                        continue
                    i=live[0];q=d['double'][i]
                    assert sum(q['n'])==336 and q['n'][1]==48
                    records[key,branch['method'],budget].append([
                        0,len(live)==1,len(live)==1 and d['misses'][i]>0,d['misses'][i]==0,
                        sum(q['hit'])/sum(q['n']),q['hit'][0]/q['n'][0],q['hit'][1]/q['n'][1],(q['trace'] or 0)/sum(q['n'])])
    print('seeds',len(seen),'support sizes',witnesses,'models compatible with all single masks',laws)
    with open('tables/coverage.csv','w') as f:
        out=csv.writer(f)
        out.writerow('law method budget seeds empty single false_single full_menu_correct double_correct different_fragment same_fragment ordinary_trace'.split())
        for k,values in records.items():out.writerow([*k,len(values),*[round(100*st.mean(x),4) for x in zip(*values)]])
if __name__=='__main__':analyze()
