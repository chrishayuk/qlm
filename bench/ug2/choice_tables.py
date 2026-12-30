import json,sys,csv,collections as c,statistics as st,pathlib as pl
d=pl.Path(sys.argv[1]);out=pl.Path(sys.argv[2]);out.mkdir(exist_ok=True)
m=json.load(open(d/'pool.model'))
y=json.load(open(d/'pool.eval'))
def save(name,cols,rows):
    with open(out/(name+'.csv'),'w',newline='') as f:
        w=csv.writer(f);w.writerow(cols.split());w.writerows(rows)
rows=[]
for test in y['tests']:
    title=test['spec']['book']
    hit=lambda i:test['out']['stats'][str(i)][0]
    base=hit(0);full=hit(m['optimal']);n=test['out']['n']
    grouped=c.defaultdict(list)
    for f in m['arms']:grouped[f['group'],f['policy']].append(f)
    for (g,key),fits in sorted(grouped.items()):
        labels=len(fits[0]['choices'])
        assert all(len(v['choices'])==len(set(v['choices']))==labels for v in fits)
        if key=='corrected':
            assert all(a['choices']==b['choices'] for a,b in zip(fits,grouped[g,'mixture']))
        values=[hit(f['winner']) for f in fits]
        uniform=grouped[g,'uniform']
        paired=[(z-hit(u['winner']))/n for z,u in zip(values,uniform)]
        se=st.stdev(paired)/len(paired)**.5
        m0=st.mean(paired)
        opt=m['full'][m['optimal']]
        loss=st.mean(opt-m['full'][f['winner']]for f in fits)
        chosen=c.Counter(f['winner'] for f in fits)
        imp=st.mean(f['impurity']/labels for f in fits)
        rows.append([title,n,g,key,len(values),labels,base,full,st.mean(values),st.mean(values)/n,loss,chosen[m['optimal']],len(chosen),st.mean(f['count']/labels for f in fits),imp,m0,m0-2.01*se,m0+2.01*se,st.mean(f['us']for f in fits)])
save('gains','book n group policy seeds labels prior full mean_hits mean_accuracy mean_train_regret selected_optimum winners answerable impurity margin_uniform low high mean_us',rows)
