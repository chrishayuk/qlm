import json,pathlib as pl,csv,sys,collections as c
d=pl.Path(sys.argv[1]);out=pl.Path(sys.argv[2]);out.mkdir(exist_ok=True)
x=json.load(open(d/'span.model'));y=json.load(open(d/'span.eval'))
def table(name,header,rows):
    with open(out/(name+'.csv'),'w',newline='') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)
rows=[]
for r in x['ranking']:
    for arm,i in r['winners'].items():
        cand=r['pool'][i] if i<len(r['pool']) else {}
        rows.append([r['side'],r['n'],arm,r['prior_count'],cand.get('word'),cand.get('hits',r['prior_count']),cand.get('off'),cand.get('cost')])
table('rank',['right','n','arm','prior','program','hits','permuted_hits','cost'],rows)
rows=[]
for v in y['words']:
    z=v['eval']
    for arm,meta in z['programs'].items():
        rows.append([v['book'],z['right'],arm,z['n'],z['frequency'],meta['hits'],meta['won'],meta['lost'],meta['emitted']])
table('word_scores',['book','right','arm','n','prior','hits','won','lost','emitted'],rows)
scores=c.defaultdict(c.Counter)
for item in y['panels']:
    for p in item['panels']:
        for arm,n,i in p['entries']:
            counts=p['scores'][i]
            scores[p['kind'],p['depth'],n,arm].update({k:v for k,v in counts.items() if k!='selected'})
            scores[p['kind'],p['depth'],n,arm].update(worlds=1,perfect=counts['correct']==counts['n'])
cols=sorted(next(iter(scores.values())))
table('transfer',['test','depth','count','arm',*cols],[list(k)+[v[f] for f in cols]for k,v in sorted(scores.items())])
