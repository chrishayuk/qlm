import pathlib as pl,json,sys,statistics as st
for f in sys.argv[1:]:
    a=list(map(json.loads,open(f)))
    if not a:continue
    print(f)
    for m in sorted(set(x['mode'] for x in a)):
        row=[]
        for p in ('same','long'):
            xs=[x['grade'] for x in a if x['mode']==m and x['part']==p]
            if xs:row.append([round(100*st.mean(x[k]/x['n'] for x in xs),2) for k in ('right','refs','history','stationary')])
        print(m,row)
    edits=[e for x in a if x['audit'] for e in x['audit'] if not e['sham']]
    if edits:print('flips/joint/ran',*(sum(e[k] for e in edits) for k in ('flips','joint')),[sum(e['ran'][i] for e in edits) for i in (0,1)])
