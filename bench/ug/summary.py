# Reporting only
import json,sys,statistics as st,collections
for fname in sys.argv[1:]:
    rows=collections.defaultdict(list)
    with open(fname) as f:
        for line in f:
            x=json.loads(line)
            rows[x['mode']].append(x)
    print(fname, 'n fit% correct% refs% trace% median_candidates median_ms')
    for mode,x in rows.items():
        print(mode,len(x), *(round(v,2) for v in [100*st.mean(y['fit']['hits']==y['fit']['train'] for y in x),*(100*st.mean(y['score'][m]/y['score']['n'] for y in x) for m in ('right','refs','exact_trace')),st.median(y['fit']['examined'] for y in x),st.median(y['fit']['us'] for y in x)/1000]))
