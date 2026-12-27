"""Verify recorded outputs without executing an archived binary. Print the measured counts."""
from pathlib import Path
import hashlib,sys,json,collections
if not __debug__:raise RuntimeError('Use assertions')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def rows(p):return list(map(json.loads,p.read_text().splitlines()))
root=Path(sys.argv[1])
if (root/'SHA256SUMS').exists():
    for line in (root/'SHA256SUMS').read_text().splitlines():
        h,p=line.split('  ',1)
        assert sha(root/p)==h,p
q=root/'qualification'
plan=read(q/'plan.json')
assert plan['revision']=='cbb764f45fb7bc209bee98c7359c495efc4abd17'
for p,h in plan['inputs'].items():assert sha(Path(__file__).resolve().parent.parent/'native-learner'/p)==h
summary=collections.defaultdict(collections.Counter)
arms=collections.defaultdict(set)
for seed in plan['seeds']:
    d=q/str(seed)
    assert sha(d/'frozen.json')==read(q/'sealed.json')[str(seed)]
    for name,h in read(d/'frozen.json').items():assert sha(d/name)==h
    for item in rows(d/'cost.jsonl'):
        assert sha(d/item['output'])==item['sha256']
    for fit in sorted(d.glob('*.fit')):
        name=fit.stem
        z=read(fit);f=z['fit'];s=summary[name]
        assert f['sources'][0]['sha256']==sha(d/(name+'.json'))
        s.update(runs=1,expansions=f['expansions'],work=f['work'],us=z['us'])
        if not z['checkpoint']:
            assert 'OutOfBudget' in f['queries'] and not (d/name).exists()
            continue
        m=read(d/name/'manifest.json')
        assert m['provenance']['engine_revision']==plan['revision']
        cap=m['config']['occurrence_read']['capability']
        assert cap in m['config']['capabilities']['capabilities']
        arms[name].add(cap)
        s.update(fits=1,nodes=len(z['graph']['nodes']))
        if name=='probe':continue
        a=d/(name+'.test');b=d/(name+'.repeat')
        assert a.read_bytes()==b.read_bytes()
        output=rows(a)
        assert output[0]['checkpoint_id']==z['checkpoint']
        idx=1
        for kind in ['distinct','mixed','alias']:
            given=read(d/'held.json')[kind]
            recorded=next(y for y in rows(d/'evaluation.jsonl') if y['kind']==kind and y['name']==name)
            tally=collections.Counter()
            for scene in given:
                row=output[idx];idx+=1
                if 'error' in row:
                    tally['refused']+=1;continue
                dist=row['distribution']
                terms=dist['evidence']['decisions'][0]['terms']
                assert terms['capability']==cap and dist['replay_equal']
                words=scene['prompt'].split()
                assert len(words)==len(terms['occurrences'])
                assert len({i for i,v in terms['occurrences']})==len(words)
                if kind=='alias': assert terms['occurrences'][-1][1]==terms['occurrences'][-2][1]
                best=terms['word']
                assert dist['log_probs'][best]==max(dist['log_probs'])
                word=dist['vocab'][best] if best<len(dist['vocab']) else None
                tally.update(source=word==words[-1],hits=word==words[-2],read=terms['reads']==[len(words)-2],last=terms['reads']==[len(words)-1])
            assert all(recorded[k]==tally[k] for k in ['read','source','hits','last','refused'])
            s.update(tally);s['n']+=len(given)
            s[kind+'Hit']+=tally['hits' if name in ['warm','wrong','pool','cold','extended'] else 'source']
        assert len(output)==idx
    for x in rows(d/'effects.jsonl'):
        s=summary[x['model']]
        if x['demanded']:
            s['demanded']+=1;s['named_missing']+=x.get('missing',False)
        else:
            s['unrelated']+=1;s['unchanged']+=x.get('unchanged',False);s['undo']+=x.get('restored',False)
    for x in rows(d/'agreement.jsonl'):
        s=summary[x['model']]
        assert sum(x['tn_fp_fn_tp'])+x['abstained']==728
        s.update(dict(zip(('tn','fp','fn','tp'),x['tn_fp_fn_tp'])))
        s['abstained']+=x['abstained']
for k,s in summary.items():s.update(unique=len(arms[k]))
print(json.dumps(summary,sort_keys=True,indent=1))
