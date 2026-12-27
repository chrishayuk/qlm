"""Intervention and negative controls. CLI predictions only. Frozen before held execution."""
from study import *
def edits(name,seed):
    docs=[]
    for i,n in enumerate([4,6,9,14]):
        a=words(seed+3500+i,n)
        a[-1]=a[-2]
        docs.append(' '.join(a))
    original=predict(name,docs,name+'.intact')
    cuts=[]
    for x,p in zip(original,docs,strict=True):
        if 'distribution' not in x:continue
        t=x['distribution']['evidence']['decisions'][0]['terms']
        aa,bb=t['occurrences'][-2:]
        assert aa[0]!=bb[0] and aa[1]==bb[1]
        for token in [aa[0],bb[0]]:
            cuts.append(dict(prompt=p,max_tokens=0,distribution=True,edits=[dict(token=token,attached=False),dict(token=token,attached=True)]))
    if not cuts:return
    write(name+'.requests',cuts)
    altered=predict(name,cuts,name+'.cuts')
    again=predict(name,cuts,name+'.cuts2')
    for x,y,c in zip(altered,again,cuts,strict=True):
        token=c['edits'][0]['token']
        intact=original[docs.index(c['prompt'])]['distribution']
        t=intact['evidence']['decisions'][0]['terms']
        demanded=any(t['occurrences'][a][0]==token for a in t['reads'])
        result={'model':name,'token':token,'demanded':demanded,'reads':t['reads'],'error':x.get('error')}
        assert x.get('error')==y.get('error') and x.get('interventions')==y.get('interventions')
        if 'error' in x:
            result['missing']=f'Unresolved({token})' in x['error']
        else:
            cut,undo=x['interventions']
            assert cut['replay_equal'] and undo['replay_equal']
            result.update(unchanged=cut['log_probs']==intact['log_probs'],restored=undo['log_probs']==intact['log_probs'] and undo['evidence']['decisions']==intact['evidence']['decisions'] and undo['identity_links']==intact['identity_links'])
        with open('effects.jsonl','a') as f:print(json.dumps(result),file=f)
    rollback=predict(name,docs,name+'.rollback')
    assert [x.get('distribution') for x in original]==[x.get('distribution') for x in rollback]
def agreement(seed):
    # Unordered within-bag comparisons. Inputs are independent prompts with no pairs or ids exposed.
    # Every permutation contains exactly the same words, shared with all distractors.
    rng=random.Random(seed+19000)
    prompts=[];gold=[]
    for j in range(8):
        a=words(seed+29000+j,7)
        for i in range(14):
            r=a[:];rng.shuffle(r);prompts.append(' '.join(r));gold.append(r[-2])
    write('equivalence.json',dict(prompts=prompts,gold=gold))
    for name in ['prior','warm','cold','other','wrong','pool']:
        if not Path(name).is_dir():continue
        resp=predict(name,prompts,name+'.pairs')
        preds=[]
        for row in resp:
            if 'distribution' not in row:preds.append(None);continue
            d=row['distribution']
            k=max(range(len(d['log_probs'])),key=d['log_probs'].__getitem__)
            preds.append(d['vocab'][k] if k<len(d['vocab']) else None)
        cm=[0]*4;abstained=0
        for i,x in enumerate(preds):
            for j in range(i//14*14,i):
                if x is None or preds[j] is None:abstained+=1;continue
                cm[2*int(gold[i]==gold[j])+int(x==preds[j])]+=1
        with open('agreement.jsonl','a') as f:print(json.dumps(dict(model=name,tn_fp_fn_tp=cm,abstained=abstained)),file=f)
