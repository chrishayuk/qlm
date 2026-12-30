"""Only audit archives. No acquisition, prediction or parameter changes."""
import json,pathlib as pl,sys,itertools
from verify import digest,check

def read(p):
    with open(p) as f:
        for x in f:yield json.loads(x)
def strip(d):
    if isinstance(d,dict):return {k:strip(v) for k,v in d.items() if k not in ['ns','cold_ns','us']}
    if isinstance(d,list):return [strip(x) for x in d]
    return d
def verify(root):
    meta=json.loads((root/'freeze.json').read_text())
    for k,h in meta['digests'].items():assert digest(root/k)==h,(k,h)
    for k,h in json.loads((root/'models.json').read_text()).items():assert digest(root/k)==h
    nr=nm=auds=menus=0
    for g in meta['groups']:
        def path(ext):return root/(g+'.'+ext)
        for ext in ['model','eval','replay']:
            r=json.loads(path(ext+'.receipt').read_text())
            assert r['status']==0 and r['binary']==digest(root/'ug')
            assert r['input']==digest(path('spec' if ext=='model' else 'model'))
            assert r['output']==digest(path(ext))
        total=0
        for spec,model in zip(read(path('spec')),read(path('model')),strict=True):
            nm+=1
            if root.name=='quest':
                assert spec==model['request']
                cap=min(spec['cap'],model['selected'])
                assert model['work']['checks']==cap*spec['spec']['n']
                assert len(model['branches'])==28
                for b in model['branches']:
                    seen=set()
                    ids=set(range(cap))
                    for e in b['events']:
                        assert e['which'] not in seen and e['which']<len(model['choices'])
                        seen.add(e['which'])
                        assert set(e['live'])<=ids
                        ids=set(e['live'])
                    assert not ids or len(seen)==spec['labels']
                    auds+=len(seen)
                total+=28*8
            if root.name=='flat':
                assert spec==model['spec']
                for method,fit in zip(spec['modes'],model['fits'],strict=True):
                    assert fit['mode']==method
                    if fit['models']:assert fit['stats']['train']['hit']==spec['n']
                total+=6*len(spec['modes'])
            if root.name=='joint':
                assert spec==model['spec']
                info=model['summary']
                if g.startswith('packed'):
                    assert len(model['branches'])==2
                    total+=18
                else:
                    assert len(model['models'])==min(spec['max_models'],info['assignments'])
                    a,b=model['branches'][0],model['branches'][-1]
                    assert a['name']=='active' and b['name']=='collapse_same'
                    for left,right in zip(a['events'],b['events']):
                        assert left['chosen']==right['chosen'] and left['label']==right['label']
                        menus+=1
                    assert len(b['events'])<=len(a['events'])
                    total+=4*6*7
            if root.name=='command':
                assert spec==model['config']
                assert len(model['ledger'])==len(spec['variants'])
                for method,r in zip(spec['variants'],model['ledger'],strict=True):
                    assert r['models'][-1]['mode']==method and r['models'][-1]['count']==spec['n']
                    total+=len(r['models'])+7
            if root.name=='ask':
                assert spec==model['cfg']
                assert len(model['ledgers'])==8
                for i in range(0,8,2):
                    random,chosen=model['ledgers'][i:i+2]
                    assert random['initial']==chosen['initial']
                    if len(random['steps'])==len(chosen['steps']):
                        assert random['menu_hash']==chosen['menu_hash'];menus+=1
                for m in model['ledgers']:
                    before=len(m['initial'])
                    for step in m['steps']:
                        assert 0<=step['kept']<=before
                        if m['name'].startswith('sham'):assert not step['changed']
                        before=step['kept']
                total+=8*6
            if root.name=='stream':
                assert spec==model['cfg']
                total+=5 if g.startswith('language') else 2*len(spec['modes'])
        n=0;keys=set()
        for a,b in zip(read(path('eval')),read(path('replay')),strict=True):
            assert strip(a)==strip(b),(g,n)
            key=tuple(a.get(k) for k in ('seed','name','part','budget','count','mode','active'))
            assert key not in keys
            keys.add(key)
            if root.name=='command':
                z=a['score']
                assert z['restored']==5*z['eligible']
                auds+=z['restored']
                if a['part']=='novel':assert z['sequence_memo']==0
            if root.name=='joint':
                if g.startswith('packed'):
                    auds+=a['score']['parity']+a['score']['batch_parity']
                    assert a['score']['certified']<=a['score']['consensus']
                elif a['part']=='contrast' and a['alive']:
                    assert a['grade']['twin']+a['grade']['right']<=a['grade']['n']
            if root.name=='stream' and a.get('audit'):
                for e in a['audit']:
                    assert e['undo']==2
                    auds+=2
            n+=1
        assert n==total,(n,total,g)
        nr+=n
    print(root,nm,'fits',nr,'score rows replayed,',auds,'checks or restorations,',menus,'matched menu checks')
if __name__=='__main__':
    for path in sys.argv[1:]:
        root=pl.Path(path)
        if root.name=='confirm':check(root)
        else:verify(root)
