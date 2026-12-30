import json,sys,statistics as st,collections
for path in sys.argv[1:]:
 print(path)
 groups=collections.defaultdict(list)
 for l in open(path):
    x=json.loads(l)
    groups[x['mode']].append(x)
 for name,g in groups.items():
    z=[x['repair'] for x in g]
    print(name,len(g),'input/output',*(round(st.mean(x[k]['right']/x[k]['n'] for x in g),3) for k in ('before','score')), 'old lost',sum(t['replay_loss'] for t in z),'probes',sum(t['probed'] for t in z),'checks',sum(t['checks'] for t in z),'ms',round(st.mean(t['elapsed_us'] for t in z)/1e3,1))
