"""Refit a campaign in *reverse seed order*, keeping ablations within a seed together.
No algorithmic changes. This detects hidden state across independent fits.
"""
from reproduce import *
import collections as co
def streams(reference,stage):
    expected=co.defaultdict(hashlib.sha256)
    counts=co.Counter()
    for row in load(reference):
        key=seed(row)
        msg=json.dumps(clean(row),sort_keys=True,separators=(',',':'),allow_nan=False)
        expected[key].update((msg+'\n').encode())
        counts[key]+=1
    return {str(k):[counts[k],h.hexdigest()] for k,h in expected.items()}
def run_stage(study,stage,dest):
    old=pl.Path('runs')/study
    root=pl.Path(dest)/study
    root.mkdir(parents=True,exist_ok=True)
    meta=json.loads((old/'freeze.json').read_text())
    for filename,h in meta['digests'].items():assert digest(old/filename)==h
    for filename,h in json.loads((old/'models.json').read_text()).items():assert digest(old/filename)==h
    exe=(old/'ug').resolve()
    assert stage in ['fit','evaluate']
    result={}
    for g in meta['groups']:
        def path(ext):return root/(g+'.'+ext)
        def orig(ext):return old/(g+'.'+ext)
        marker=path(stage+'.verified')
        if marker.exists():
            r=json.loads(marker.read_text())
            assert r['binary']==digest(exe)
            for ext,h in r['written'].items():assert digest(path(ext))==h
            result[g]=r['records']
            continue
        which={
         'confirm':(['train',str(path('fit'))],['eval']),
         'command':(['lex'],['read']),
         'ask':(['ask'],['audit']),
         'stream':(['sentence'],['readtext']) if g.startswith('language') else (['stream'],['history']),
         'joint':(['compact'],['expand']) if g.startswith('packed') else (['joint'],['contest']),
         'flat':(['flat'],['listen']),
         'quest':(['quest'],['challenge'])
        }[study]
        if stage=='fit':
            original=orig('spec').read_bytes().splitlines()
            with path('spec').open('xb') as f:
                for line in reversed(original):f.write(line+b'\n')
            execute(exe,which[0],path('spec'),path('model'))
            checked=['model','fit'] if study=='confirm' else ['model']
            written=['spec',*checked]
        else:
            assert digest(path('model'))==json.load(open(path('fit.verified')))['written']['model']
            assert digest(orig('eval'))==json.load(open(orig('eval.receipt')))['output']
            execute(exe,which[1],path('model'),path('eval'))
            checked=['eval'];written=checked
        signatures={}
        counts={}
        for ext in checked:
            before=streams(orig(ext),ext)
            after=streams(path(ext),ext)
            assert before==after,(study,g,ext,[k for k in before if before[k]!=after.get(k)])
            assert list(before)==list(reversed(after))
            counts[ext]=sum(v[0] for v in before.values())
            signatures[ext]=after
        result[g]=counts
        save(marker,dict(binary=digest(exe),written={ext:digest(path(ext)) for ext in written},records=counts,by_seed=signatures))
        print(time.strftime('%T',time.gmtime()),study,g,counts,flush=True)
    if not (root/(stage+'.verified')).exists():save(root/(stage+'.verified'),result)
if __name__=='__main__':
    for campaign in sys.argv[3:]:run_stage(campaign,sys.argv[2],sys.argv[1])
