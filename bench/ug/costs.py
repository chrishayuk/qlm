"""Resources for original frozen studies only. macOS wait4 ru_maxrss is bytes."""
from metrics import *
all_keys=['confirm','command','ask','stream','joint','flat','quest']
def budget(k):
    path=ROOT/k
    parts=groups(k)
    d=dict(study=k,groups=len(parts),specs=0,models=0,rows=0)
    rss=[]
    for stage in ['model','eval','replay']:
        seconds=0;cpu=0
        for g in parts:
            q=json.load(open(path/(g+'.'+stage+'.receipt')))
            assert q['status']==0
            rss.append(q['rss'])
            seconds+=q['seconds'];cpu+=q['user']
            if stage=='model':d['specs']+=sum(1 for _ in open(path/(g+'.spec')))
            if stage!='replay':d['models' if stage=='model' else 'rows']+=sum(1 for _ in open(path/(g+'.'+stage)))
        d[stage+'_wall_s']=round(seconds,3)
        d[stage+'_user_s']=round(cpu,3)
    d['peak_MiB']=round(max(rss)/2**20,2)
    return d
if __name__=='__main__':
    report=[budget(s) for s in all_keys]
    with open('tables/resources.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=report[0].keys())
        w.writeheader();w.writerows(report)
    print('all',*[str(k)+'='+str(round(sum(v[k] for v in report),2)) for k in list(report[0])[1:-1]])
