from collections import defaultdict
from pathlib import Path
from statistics import mean
import sys,json
def rows(p):
    with p.open() as f:
        for l in f:yield json.loads(l)
def assess(path):
    for g in sorted(path.glob('*.model')):
        v=list(rows(g))
        print(g.stem,len(v),'retained',sum(r['selected'] for r in v),'cuts',sum(r['fit']['stats']['cut'] for r in v),'over',sum(r['selected']>r['request']['cap'] for r in v))
        d=defaultdict(list)
        for x in rows(g.with_suffix('.eval')):d[x['part'],x['mode'],x['budget']].append(x)
        for (law,m,k),a in sorted(d.items()):
            if k not in [0,3,4,6,12]:continue
            if k==0 and m!='active':continue
            print(law,m,k,*[round(100*mean(fn(r) for r in a),2) for fn in [
                lambda x:x['alive']==0,lambda x:x['alive']==1,lambda x:x['score']['mask']/x['score']['n'],
                lambda x:x['identity'] if law=='ordinary' else x['alive']==1 and x['score']['mask']!=x['score']['n'],
                lambda x:x['score']['held']['trace']/x['score']['n'] if law=='ordinary' else x['score']['old']==32]])
if __name__=='__main__':assess(Path(sys.argv[1]))
