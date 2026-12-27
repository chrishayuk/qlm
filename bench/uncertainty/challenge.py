from pathlib import Path
import sys,re,subprocess,json,math,statistics
exe,headers,corpus,main,out=[Path(p).resolve() for p in sys.argv[1:]]
out.mkdir()
for book in ['moby_dick','pride_and_prejudice']:
    raw=(corpus/(book+'.txt')).read_text().split('*** START OF THE PROJECT GUTENBERG',1)[1].split('\n',1)[1].split('*** END OF THE PROJECT GUTENBERG',1)[0]
    source=raw[list(re.finditer(r'[^\W\d_]+',raw))[80000].start():]
    for kind,n in [('char',64),('word',128)]:
        d=out/(book+'-'+kind);d.mkdir();docs=[]
        for line in re.split('[.!?]+',source)[1:]:
            seq=re.findall('[a-z]+',line.lower())
            if kind=='char':seq=list('_'.join(seq))
            if (12 if kind=='char' else 5)<=len(seq)<=(60 if kind=='char' else 40):docs.append(' '.join(seq))
        (d/'documents').write_text('\n'.join(docs))
        subprocess.run([exe,'challenge',headers/str(n)/'model',d,main/d.name],check=True,timeout=200)
        rows=json.loads((d/'challenge.json').read_text())
        agg={k:-sum(math.log2(rec[k]) for _,rec in rows)/len(rows)for k in rows[0][1]}
        control=[v for k,v in agg.items() if k.startswith('pair')]
        print(d.name,len(rows),*(round(agg[k],6)for k in ['memory','removed','sparse']),round(statistics.mean(control),6),sum(agg['sparse']<v for v in control),flush=True)
