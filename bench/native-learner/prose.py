"""Corpus coverage diagnostic and replication of prior held counts only. No policy fit."""
import csv, json, re, hashlib, sys
from pathlib import Path
prior=Path(sys.argv[1])
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def rows(k):
    return list(csv.DictReader((prior/'tables/read'/k).open()))
scores=rows('scores.csv')
for name,pos in [('pride_and_prejudice',67900),('moby_dick',111200),('frankenstein',18800)]:
    base=[r for r in rows('base.csv') if r['book']==name]
    src=prior/'corpus'/(name+'.txt')
    text=src.read_text().split('*** START OF THE PROJECT GUTENBERG',1)[1].split('\n',1)[1].split('*** END OF THE PROJECT GUTENBERG',1)[0]
    tokens=[w.lower() for w in re.findall(r'[^\W\d_]+',text)]
    n=int(base[0]['n'])
    cover={w:sum(tokens[i] in tokens[i-w:i] for i in range(pos,pos+n)) for w in [1,4,8,16,24,32,64,128,256,512]}
    assert all(cover[24]==int(r['reachable']) for r in base)
    bymodel={a:[int(r['hits']) for r in scores if r['book']==name and r['arm']==a] for a in ['plain','prior','noise']}
    assert all(len(v)==4 for v in bymodel.values())
    print(json.dumps(dict(book=name,sha=sha(src),start=pos,n=n,coverage=cover,unigram=[int(r['order1']) for r in base],bigram=[int(r['order2']) for r in base],hits=bymodel)))
