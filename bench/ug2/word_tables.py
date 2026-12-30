import pathlib as pl,sys,json,csv,statistics as st
root=pl.Path(sys.argv[1]);out=pl.Path(sys.argv[2]);out.mkdir(exist_ok=True)
summ=[];effects=[];rules=[]
for f in sorted(root.glob('*.model')):
    m=json.load(open(f))
    res=json.load(open(f.with_suffix('.eval')))
    assert res['spec']==m['spec']
    for k,(tree,meta) in m['rules'].items():rules.append([f.stem,k,json.dumps(tree),meta['leaves'],meta['hits'],meta['us'],meta['distinct'],meta['choices']])
    for name,p in zip(['train']+[s['book'] for s in res['spec']['tests']],[m['scores']]+res['panels']):
        for k,v in p['scores'].items():
            u=p['scores']['tree']
            diffs=[(a-b)/m['spec']['block'] for a,b in zip(u['blocks'],v['blocks'])]
            mean=st.mean(diffs)
            se=st.stdev(diffs)/len(diffs)**.5
            summ.append([f.stem,name,k,v['hits']/v['n']]+[v[col] for col in ('n','hits','won','lost','available','answerable','unseen','oov_hits','from_window','window_hits')]+[mean,se,sum(x>0 for x in diffs),len(diffs)])
        effects.append([f.stem,name]+[p[k] for k in ('drop_changed','drop_previous_hits','drop_stable','swapped','ran','probes','nodes','edges','us')])
for name,labels,body in [('scores','fit book arm accuracy n hits won lost in_window possible unseen unseen_hits emitted_local correct_local tree_margin block_se positive_blocks blocks',summ),('trees','fit arm rule leaves fitted_hits us distinct checks',rules),('effects','fit book changed hits_changed stable substituted ran probes nodes edges us',effects)]:
    with open(out/(name+'.csv'),'w',newline='') as f:
        w=csv.writer(f);w.writerow(labels.split());w.writerows(body)
