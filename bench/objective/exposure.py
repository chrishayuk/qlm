"""New start on every word. Same unlabeled pool chooser, no retraining."""
import json,re,sys,subprocess,collections
from pathlib import Path
src,out,cmd=map(lambda x:Path(x).resolve(),sys.argv[1:])
out.mkdir()
for i,b in enumerate(['frankenstein','moby_dick','pride_and_prejudice']):
    bank=src/'vocab'/b
    d=out/b;d.mkdir()
    text=(src/'corpus'/(b+'.txt')).read_text().split('*** START OF THE PROJECT GUTENBERG',1)[1].split('\n',1)[1].split('*** END OF THE PROJECT GUTENBERG',1)[0]
    w=re.findall(r'[^\W\d_]+',text.lower())
    pool=[dict(prompt=' '.join(w[j-24:j]),answer=w[j]) for j in range(21000,21528)]
    (d/'pool.json').write_text(json.dumps(pool))
    subprocess.run([cmd,'sample','pool.json','choice.json',str(423113+i*823),bank/'same',bank/'contrast'],check=True,cwd=d,timeout=90)
    counts=collections.Counter()
    for case in json.loads((d/'choice.json').read_text())['pools']:
        a,z=case['predictions']
        counts['disagree']+=sum(x!=y for x,y in zip(a,z))
        counts['opportunity']+=a!=z
        for source,arms in case['arms'].items():
            for method in ('active','passive'):
                counts[source+'_'+method+'_'+str(arms[method][1])]+=1
    print(b,dict(counts))
