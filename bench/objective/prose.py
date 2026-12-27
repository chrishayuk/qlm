"""Curate frozen word pools, execute native programs and verify terminal predictions."""
import json, gzip, re, hashlib, sys, subprocess,collections
from pathlib import Path
src,out,caller,cli,fitter,ngram=map(lambda p:Path(p).resolve(),sys.argv[1:])
out.mkdir()
books=['frankenstein','moby_dick','pride_and_prejudice']
def write(p,x):p.write_text(json.dumps(x))
def tokens(book):
    text=(src/'corpus'/(book+'.txt')).read_text().split('*** START OF THE PROJECT GUTENBERG',1)[1].split('\n',1)[1].split('*** END OF THE PROJECT GUTENBERG',1)[0]
    return re.findall(r'[^\W\d_]+',text.lower())
def sequence(book,start,n):
    w=tokens(book)
    return [dict(prompt=' '.join(w[j-1-(j-start)%24:j]),answer=w[j])for j in range(start,start+n)]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for i,book in enumerate(books):
    d=out/book
    d.mkdir()
    bank=src/'vocab'/book
    docs=sequence(book,16000,528)
    write(d/'pool.json',docs)
    subprocess.run([caller,'sample','pool.json','choice.json',str(423113+i*823),bank/'same',bank/'contrast'],cwd=d,timeout=90,check=True)
    with (d/'fit.log').open('wb') as f,(d/'fit.error').open('wb') as g:
        r=subprocess.run([fitter,src/'books'/book/'model',bank/'probe','pool.json','new','24','4','4','5200000','104000000','--lexical'],cwd=d,stdout=f,stderr=g,timeout=180)
    assert r.returncode==0 or 'answer outside observed forms' in (d/'fit.error').read_text()
    print(book,'fit status',r.returncode,flush=True)
seal={str(f.relative_to(out)):digest(f) for f in out.rglob('*')if f.is_file()}
write(out/'seal.json',seal)
for book in books:
    d=out/book
    docs=sequence(book,18000,240)
    write(d/'held.json',docs)
    (d/'contexts').write_text(''.join(r['prompt'].split()[-1]+'\n'for r in docs))
    req=''.join(json.dumps(dict(prompt=r['prompt'],max_tokens=0,distribution=True))+'\n' for r in docs).encode()
    base=src/'books'/book
    cmp=subprocess.check_output([ngram,base/'train',d/'contexts'],text=True,timeout=10)
    (d/'counts').write_text(cmp)
    counts=collections.Counter()
    anchor=json.load(open(src/'vocab'/book/'probe.fit'))['fit']['symbols'][0]
    for r,line in zip(docs,cmp.splitlines(),strict=True):
        u,b=line.split(); y=r['answer']
        counts['unigram']+=u==y
        counts['bigram']+=b==y
        counts['reachable']+=y in r['prompt'].split() or y==anchor
        counts['local']+=y in r['prompt'].split()
    for key in ['base','same','contrast']:
        model=base/'model' if key=='base' else src/'vocab'/book/key
        def predict():
            p=subprocess.run([cli,'run',model],input=req,capture_output=True,timeout=90)
            assert p.returncode in [0,1]
            return p.stdout
        raw=predict()
        assert raw==predict()
        (d/(key+'.gz')).write_bytes(gzip.compress(raw,mtime=0))
        for r,line in zip(docs,raw.splitlines()[1:],strict=True):
            x=json.loads(line)
            if 'error'in x:
                counts[key+'_refuse']+=1
                continue
            dist=x['distribution']; assert dist['replay_equal']
            idx=max(range(len(dist['log_probs'])),key=dist['log_probs'].__getitem__)
            v=dist['vocab']
            counts[key+'_end']+=idx==len(v)
            counts[key+'_word']+=idx<len(v) and v[idx]==r['answer']
            if key!='base':
                t=dist['evidence']['decisions'][0]['terms']
                counts[key+'_reads']+=bool(t['reads'])
                counts[key+'_nonlocal']+=idx<len(v) and v[idx]==r['answer'] and v[idx] not in r['prompt'].split()
    for x in json.load(open(d/'choice.json'))['pools']:
        for source,arms in x['arms'].items():
            for method in ('active','passive'):
                _,survive,_=arms[method]
                counts[source+'_'+method+'_'+str(survive)]+=1
    write(d/'results.json',counts)
    print(book,dict(counts),flush=True)
assert all(digest(out/f)==h for f,h in seal.items())
