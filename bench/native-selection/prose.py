"""Curate held prose excerpts, invoke stock QLM and count coverage."""
import collections, gzip, re, json, sys, subprocess, hashlib, time
from pathlib import Path
cli,corpus,out=map(lambda p:Path(p).resolve(),sys.argv[1:])
books=['pride_and_prejudice','frankenstein','moby_dick']
out.mkdir()
for name in books:
    p=corpus/(name+'.txt')
    data=p.read_text().split('*** START OF THE PROJECT GUTENBERG',1)[1].split('\n',1)[1].split('*** END OF THE PROJECT GUTENBERG',1)[0]
    tokens=re.findall(r'[^\W\d_]+',data.lower())
    d=out/name
    d.mkdir()
    words=tokens[12500:12596]
    (d/'source.sha256').write_text(hashlib.sha256(p.read_bytes()).hexdigest()+'\n')
    (d/'train').write_text(''.join(' '.join(words[i:i+24])+'\n' for i in range(0,96,24)))
    start=time.perf_counter()
    with (d/'stdout').open('wb') as f,(d/'stderr').open('wb') as g:
        p=subprocess.run([cli,'acquire','train','model','ledger','2026-12-27T15:06:00Z','4','24','4096','150000','12','100','96','4096'],cwd=d,timeout=240,stdout=f,stderr=g)
    print(name,p.returncode,time.perf_counter()-start,flush=True)
    if p.returncode: continue
    model=json.loads((d/'stdout').read_text())
    (d/'frozen').write_text(hashlib.sha256((d/'model/manifest.json').read_bytes()).hexdigest())
    docs=[(tokens[i-24:i],tokens[i]) for i in range(12800,12960)]
    (d/'held').write_text(json.dumps(docs))
    req=''.join(json.dumps(dict(prompt=' '.join(a),max_tokens=0,distribution=True))+'\n' for a,_ in docs).encode()
    def call():return subprocess.run([cli,'run','model'],input=req,stdout=subprocess.PIPE,cwd=d,timeout=100,check=True).stdout
    raw=call()
    assert raw==call()
    (d/'raw.gz').write_bytes(gzip.compress(raw,mtime=0))
    freq=collections.Counter(words)
    modal=sorted(w for w in freq if freq[w]==max(freq.values()))
    score=collections.Counter()
    for line,(a,y) in zip(raw.splitlines()[1:],docs,strict=True):
        j=json.loads(line)['distribution']
        assert j['replay_equal']
        b=max(range(len(j['log_probs'])),key=j['log_probs'].__getitem__)
        w=j['vocab'][b] if b<len(j['vocab']) else None
        score['n']+=1
        score['word']+=int(w==y)
        score['correct_nonlocal']+=int(w==y and y not in a)
        score['local']+=int(y in a)
        score['vocab']+=int(y in freq)
        score['union']+=int(y in a or y in freq)
        score['modal']+=int(y==modal[0])
        score['different']+=int(w!=modal[0])
    (d/'outcomes.json').write_text(json.dumps(dict(score=score,modes=modal,winner=model['winner'],trials=model['trials'])))
    print(score,flush=True)
