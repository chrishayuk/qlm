"""Paired descriptive estimates over complete independent seed clusters, not rows."""
from collections import defaultdict
import csv,json,math,statistics
from pathlib import Path
arm=defaultdict(list)
for k,(s,e) in enumerate(zip(map(json.loads,open('runs/grow/edits.spec')),map(json.loads,open('runs/grow/edits.eval')),strict=True)):
    assert s['seed']==e['seed']
    group='shift' if s['unanchored'] else ('aligned' if s['tied'] else 'offset')
    rows={i['arm']:i['out'] for i in e['scores'] if i['regime']=='long' and i['count']==16}
    for name,z in rows.items():
        arm[group,name].append((rows['both']['refs']-z['refs'])/z['n'])
with open('tables/grow/paired.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['family','versus','seeds','wins','losses','ties','gain','lo','hi'])
    for (g,name),v in sorted(arm.items()):
        m=statistics.mean(v);width=1.96*statistics.stdev(v)/math.sqrt(len(v))
        w.writerow([g,name,len(v),sum(x>0 for x in v),sum(x<0 for x in v),v.count(0),m,m-width,m+width])
