"""Read-only aggregation. A row contributes at most once per fitted seed and condition.
Percentages use *all* test items, except named ratios with an explicit denominator.
"""
import json,sys,statistics as st,csv,pathlib as pl,collections as co,math
ROOT=pl.Path('runs')
def rows(f):
    with open(f) as stream:
        for x in stream:yield json.loads(x)
def read(k,g,ext='eval'):return rows(ROOT/k/(g+'.'+ext))
def groups(k):return json.load(open(ROOT/k/'freeze.json'))['groups']
def pct(z,fields):
    return {f:100*z[f]/z['n'] for f in fields.split() if f in z and z['n']}
def scalar(z,keys):return {k:z[k] for k in keys.split() if k in z and z[k] is not None}
def bits(z,*keys):return {k:100*int(z[k]) for k in keys}
def cases(k,g):
    for a in read(k,g):
        seed=a['seed'];phase=a.get('part','test');mode=a.get('mode',a.get('name','beam'));budget=a.get('budget',a.get('count',''))
        z=a.get('score',a.get('grade',{}));d={}
        if k in ['confirm','ask']:
            d=pct(z,'right refs exact_trace defined')
            if k=='confirm':
                d.update(scalar(a,'exec_us nodes edges'))
                if a['base']:d.update({'base_'+key:100*v/z['n'] for key,v in a['base'].items()})
                if a['audit']:
                    d.update(pct(a['audit'],'intact redirected removed_to_query sham'))
                    d['applicable']=int(a['audit']['applicable'])*100
            else:
                d.update(scalar(a,'used kept initial'));d.update(bits(a,'matched','covered'))
                d.update(single=100*(a['kept']==1),wrong_single=100*(a['kept']==1 and not a['matched']),empty=100*(not a['kept']))
        elif k=='command':
            d=pct(z,'hit refs actions sequence_memo covered coincide cue_edit via_alt via_remove via_same cue_alt cue_missing sham eligible')
            d.update(scalar(z,'us nodes edges'));d['left']=a['left']
        elif k=='stream':
            d=pct(z,'right refs history stationary changed change_hits')
            d.update(scalar(z,'nodes edges us'))
            if a.get('retention'):
                d['preserved'],d['replaced']=[v['right']*100/v['n'] for v in a['retention']]
            if a.get('audit'):
                for sham,p in [(True,'sham_'),(False,'edit_')]:
                    edits=[q for q in a['audit'] if q['sham']==sham]
                    for key in ['flips','joint','updated','exact','preserved']:
                        d[p+key]=100*st.mean(q[key] for q in edits)/z['n']
                    for i,title in enumerate(['linear','balanced']):
                        for field in ('ran','ns'):d[p+title+'_'+field]=st.mean(q[field][i] for q in edits)
                    d[p+'cold_ns']=st.mean(q['cold_ns'] for q in edits)
        elif k=='joint':
            if g.startswith('packed'):
                mode='active' if a['active'] else 'random'
                d=pct(z,'correct history certified truth consensus refused parity batch_parity unseen')
                d.update(scalar(a,'members groups used'));d.update(bits(a,'complete'))
                for key in ('meter','naive','batch'):
                    for col,v in scalar(a[key],'cells logical ns partition_nodes us tests nodes').items():d[key+'_'+col]=v
            else:
                d=pct(z,'right history refs any agreed agreed_right twin split plurality')
                d.update(alive=a['alive'],empty=100*(a['alive']==0))
        elif k=='flat':
            d=pct(z,'hit refs trace stationary both needed changed')
            d.update(scalar(z,'nodes edges us'))
            d.update(identity=100*bool(a['identity'] and a['identity'][-1]),available=100*a['truth'])
        elif k=='quest':
            d=pct(z,'mask')
            d.update(old=100*z['old']/32,empty=100*(a['alive']==0),single=100*(a['alive']==1),used=a['used'],alive=a['alive'],false=100*(a['alive']==1 and z['mask']<z['n']))
            d.update(bits(a,'complete'))
            if phase=='ordinary':
                d.update(bits(a,'identity','available'))
                d.update(pct(z['held'],'hit trace refs'))
        else:raise ValueError(k)
        yield (g,phase,mode,budget),seed,d
def fits(k,g):
    for x in read(k,g,'fit' if k=='confirm' else 'model'):
        if k=='confirm':
            c=x['spec'];a=x['evidence'];z=a.get('fit',a)
            d=scalar(z,'nodes edges cells examined first_exact prep us probed restored nrun checks matched_ran single_ran matched_warm cold_single harmful new_loss replay_loss elapsed_us errors')
            if 'errors' in z:
                d['errors']=z['errors'][['fixed','repeat','guard'].index(x['mode'])]
                d['train']=100*(1-d['errors']/c['n'])
            d['bytes']=x['bytes']
            if 'hits' in z and z['train']:d.update(train=100*z['hits']/z['train'],perfect=100*(z['hits']==z['train']),ties=len(z['tied']))
            if a.get('sources'):d.update(scalar(a['sources'],'one_us multi_us compress_us'))
            if 'changes' in z:d['changes']=len(z['changes'])
            yield (g,'fit',x['mode'],''),c['seed'],d
        elif k=='ask':
            for z in x['ledgers']:
                d=dict(initial=len(z['initial']),setup_us=x['setup_us'],labels=len(z['steps']))
                for metric in ['elapsed_us','nodes','compared','changed']:d[metric]=sum(v[metric] for v in z['steps'])
                yield (g,'fit',z['name'],''),x['cfg']['seed'],d
        elif k=='command':
            for q in x['ledger']:
                for i,m in enumerate(q['models']):
                    z=q['stats'][i] if isinstance(q['stats'],list) else q['stats']
                    d=scalar(z,'candidates nodes edges us seen scored')
                    d.update(left=m['left'],fit=100*(m['model'] is not None),bytes=len(json.dumps([m['model'],m['vocab'],m['library']],separators=(',',':'))))
                    if 'passes' in z:
                        cut=any(p['cut'] for p in z['passes'])
                        d.update(cut=100*cut,unique=100*(m['left']==1 and not cut))
                        for key in ['edge_tests','pruned','searches','checks']:d[key]=sum(p[key] for p in z['passes'])
                    else:d['cut']=100*int(bool(z['truncated']))
                    yield (g,'fit',m['mode'],m['count']),x['config']['seed'],d
        elif k=='stream':
            models=x.get('models',{'beam':x.get('fit')})
            for mode,z in models.items():
                if not z:continue
                d=scalar(z,'nodes edges us examined')
                d.update(train=100*z['hits']/x['cfg']['n'],perfect=100*(z['hits']==x['cfg']['n']),bytes=len(json.dumps(z['best'],separators=(',',':'))))
                if mode in x.get('prior',{}):d['prior_us']=x['prior'][mode]['us']
                yield (g,'fit',mode,''),x['cfg']['seed'],d
        elif k=='joint':
            z=x['summary']
            for b in x['branches']:
                d=scalar(z,'us nodes edges assignments groups')
                d.update(bits(z,'search_cut','expansion_cut'))
                d['calls']=z['work']['searches'];d['labels']=len(b['events'])
                if 'active' in b:
                    mode='active' if b['active'] else 'random'
                    d.update(scalar(b['work'],'logical cells panels ns checked protected'))
                    d['refusal']=int(b['refused'])*100
                else:
                    mode=b['name'];d['query_us']=b['cost']['us'];d['tests']=b['cost']['tests']
                yield (g,'fit',mode,''),x['spec']['seed'],d
        elif k=='flat':
            for f in x['fits']:
                z=f['stats'];d=scalar(z,'us ties nodes vocab actions')
                d.update(cut=100*z['cut'],fit=100*bool(f['models']),solutions=len(f['models']),searches=sum(p['searches'] for p in z['work']))
                yield (g,'fit',f['mode'],''),x['spec']['seed'],d
        elif k=='quest':
            z=x['fit']['stats']
            d=scalar(z,'us nodes ties')
            d.update(cut=100*z['cut'],over=100*(x['selected']>x['request']['cap']),table_us=x['work']['us'],tests=x['work']['evaluations'],checked=x['work']['checks'])
            for b in x['branches']:
                yield (g,'fit_'+b['oracle'],b['method'],''),x['request']['spec']['seed'],dict(d,rank_us=b['us'],used=len(b['events']))
def summarize(k):
    result=co.defaultdict(dict)
    for g in groups(k):
        for records in (fits,cases):
            for key,seed,d in records(k,g):
                assert seed not in result[key]
                result[key][seed]=d
    return result
def save(k):
    out=pl.Path('tables');out.mkdir(exist_ok=True)
    results=summarize(k)
    with (out/(k+'.csv')).open('w') as f:
        w=csv.writer(f)
        w.writerow('group part mode budget metric seeds mean median sd min max'.split())
        for key,values in results.items():
            for col in sorted(set().union(*(row.keys() for row in values.values()))):
                x=[r[col] for r in values.values() if col in r]
                assert all(isinstance(a,(int,float)) for a in x),(key,col,x[:1])
                w.writerow([*key,col,len(x),st.mean(x),st.median(x),st.stdev(x) if len(x)>1 else '',min(x),max(x)])
    print(k,len(results),'conditions')
if __name__=='__main__':
    for k in sys.argv[1:]:save(k)
