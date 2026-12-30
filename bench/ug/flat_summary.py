import json,pathlib as pl,sys,statistics as st
def read(p):
    with open(p) as f:
        for l in f:yield json.loads(l)
def stats(folder):
    for f in sorted(folder.glob('*.model')):
        obs=list(read(f))
        if not obs:continue
        for i,arm in enumerate(obs[0]['spec']['modes']):
            fits=[r['fits'][i] for r in obs]
            costs=[r['stats'] for r in fits]
            v=f.with_suffix('.eval')
            results=[r for r in read(v) if r['mode']==arm] if v.exists() else []
            print(f.stem,arm,len(obs),'cuts',sum(r['cut'] for r in costs),'fit',sum(bool(r['models']) for r in fits),'median sols/ties/work/time',st.median(len(r['models']) for r in fits),st.median(r['ties'] for r in costs),st.median(sum(t['searches'] for t in r['work']) for r in costs),round(st.median(r['us'] for r in costs)/1000,1))
            if results:
                base=[r for r in results if r['part']=='paired']
                print(' exact',sum(bool(r['identity'] and r['identity'][-1]) for r in base),'truth',sum(r['truth'] for r in base),'in',len(base))
                for p in ['paired','broken','unknown','erase','shift','long']:
                    rows=[r['score'] for r in results if r['part']==p]
                    if rows:print(' ',p,*[round(100*sum(r[k] for r in rows)/sum(r['n'] for r in rows),1) for k in ('hit','refs','trace','stationary','both')],sum(r['changed'] for r in rows),sum(r['needed'] for r in rows))
if __name__=='__main__':stats(pl.Path(sys.argv[1]))
