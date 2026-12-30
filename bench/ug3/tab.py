import json,csv,math,statistics
from collections import defaultdict,Counter
from pathlib import Path
import sys
def setup():
    r,d=map(Path,sys.argv[1:3]);d.mkdir(exist_ok=True,parents=True)
    return r,d
def stream(r,stem):
    with open(r/(stem+'.model')) as a,open(r/(stem+'.eval')) as b:
        for x,y in zip(a,b,strict=True):
            yield json.loads(x),json.loads(y)
def write(d,name,h,rows):
    with (d/(name+'.csv')).open('w',newline='') as f:
        w=csv.writer(f);w.writerow(h);w.writerows(rows)
def summarize(d,name,key,data):
    h=sorted(set().union(*data.values()))
    write(d,name,key+h,[(*k,*[row[z] for z in h]) for k,row in sorted(data.items())])
def paired(d,name,key,data):
    def stats(v):
        m=statistics.mean(v)
        width=1.96*statistics.stdev(v)/math.sqrt(len(v)) if len(v)>1 else 0
        return [len(v),sum(x>0 for x in v),sum(x<0 for x in v),m,m-width,m+width]
    write(d,name,key+['pairs','wins','losses','delta','lo','hi'],[(*k,*stats(v)) for k,v in sorted(data.items())])
def delta(d,key,name,v):d[(*key,name)].append(v)
def numerics(row):return {k:int(v) for k,v in row.items() if isinstance(v,int)}
