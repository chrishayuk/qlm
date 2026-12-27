"""Independent numerical check of stock QLM outputs. No models are fitted here."""
import collections,math,json,gzip,sys
from pathlib import Path
for d in sorted(Path(sys.argv[1]).iterdir()):
    words=(d/'train').read_text().split()
    counts=collections.Counter(words)
    lines=len((d/'train').read_text().splitlines())
    held=json.loads((d/'held').read_text())
    trials=[json.loads(l) for l in (d/'ledger').read_text().splitlines()]
    init=trials[0]
    rules=[r for r in trials if r['policy']['rules']]
    gain=init['loss']-min(r['loss'] for r in rules)
    gap=min(r['loss']+r['bits'] for r in rules)-init['loss']-init['bits']
    assert not json.load(open(d/'stdout'))['winner']['policy']['rules']
    err=norm=0
    res=collections.Counter()
    for line,(a,y) in zip(gzip.open(d/'raw.gz').readlines()[1:],held,strict=True):
        row=json.loads(line)['distribution']
        p=[math.exp(lp) for lp in row['log_probs']]
        v=row['vocab']
        assert v[-1]=='<other>' and len(p)==len(v)+1 and row['replay_equal']
        n=len(words)+lines
        spell=[.25*2**(-9*len(w.encode())) for w in v[:-1]]
        expected=[s+.5*counts[w]/n for w,s in zip(v,spell)]+[.25-sum(spell),.25+.5*lines/n]
        err=max(err,max(abs(x-z)for x,z in zip(p,expected,strict=True)))
        norm=max(norm,abs(sum(p)-1))
        res['end_top']+=p[-1]==max(p)
        res['residual_second']+=p[-2]==max(p[:-1])
        res['available']+=y in v
        res['lexical_hits']+=v[p.index(max(p[:-2]))]==y
        res['modal_hits']+=max(sorted(counts),key=counts.get)==y
        res['count']=res['count']+1
    print(json.dumps(dict(book=d.name,ledger=len(trials),gain_before_charge=gain,gap_after_charge=gap,err=err,norm=norm,maximum_lexical=max(p[:-2]),end=p[-1],**res)))
    assert err<1e-12 and norm<1e-12
