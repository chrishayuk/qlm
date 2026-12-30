from metrics import *
for g in groups('joint'):
    obs=list(read('joint',g,'model'))
    print(g,'counts',co.Counter((v['summary']['groups'],len(v['summary']['group_ids']),v['summary']['search_cut'],v['summary']['expansion_cut']) for v in obs).most_common(4))
    if g.startswith('explicit'):
        print('any cuts',sum(x['summary']['search_cut'] or x['summary']['expansion_cut'] for x in obs))
        active=[v['branches'][0]['events'] for v in obs]
        first=[next((i+1 for i,r in enumerate(branch) if len(r['remain'])==1),13) for branch in active]
        print('singleton reached',sum(n<=12 for n in first),'median questions censored at 13',st.median(first))
        continue
    tests=[x for x in read('joint',g) if x['active'] and x['budget']==0]
    print('cells per scene',*[sum(r['meter'][k] for r in tests) for k in ['cells','logical','panels']])
    print('eligible parity',*[sum(t['score'][k] for t in tests) for k in ['n','parity','batch_parity','refused']])
    q=[x for x in tests if x['score']['batch_parity']]
    for p in ['all','novel','cross','contrast']:
        rows=[x for x in q if p=='all' or x['part']==p]
        print(p,len(rows),*[round(sum(f(r) for r in rows),3) for f in [lambda r:r['meter']['ns']/1e9,lambda r:r['naive']['ns']/1e9,lambda r:r['batch']['us']/1e6]],'naive checked',sum(r['score']['parity'] for r in rows))
    for arm in [True,False]:
        b=[q for item in obs for q in item['branches'] if q['active']==arm]
        print('policy',arm,'refused',sum(r['refused'] for r in b),'checked/protected/cells/logical',*[sum(r['work'][k] for r in b) for k in ['checked','protected','cells','logical']])
