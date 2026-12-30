"""Development analysis. All decisions and predictions in Rust."""
import pathlib as pl,json,sys,statistics as s
def rows(path):
    with path.open() as f:
        for l in f:yield json.loads(l)
def report(root):
    for f in sorted(root.glob('*.model')):
        for r in rows(f):
            a=r['summary']
            print(f.stem,r['spec']['seed'],a['groups'],a['assignments'],a['search_cut'],round(a['us']/1000,1),a['work']['searches'],[(len(b['events']),b['refused'],b['work']['checked'],round(b['work']['ns']/1e6,1),b['work']['logical'],b['work']['cells']) for b in r['branches']])
        v=f.with_suffix('.eval')
        if not v.exists():continue
        z=[r for r in rows(v) if r['active']]
        for p in sorted(set(r['part'] for r in z)):
            a=[r for r in z if r['part']==p]
            for k in sorted(set(r['budget'] for r in a)):
                q=[r for r in a if r['budget']==k]
                print(p,k,*[sum(r['score'][key] for r in q) for key in ('correct','certified','history','truth','n','parity','refused')],*[sum(r['meter'][key] for r in q) for key in ('logical','cells')],round(sum(r['meter']['ns'] for r in q)/1e6,1))
if __name__=='__main__':report(pl.Path(sys.argv[1]))
