import json,math,re,sys,subprocess
from pathlib import Path
exe,src,headers,main,out=map(lambda x:Path(x).resolve(),sys.argv[1:])
out.mkdir()
for f in sorted((src/'corpus').glob('*.txt')):
    raw=f.read_text().split('*** START OF THE PROJECT GUTENBERG',1)[1].split('\n',1)[1].split('*** END OF THE PROJECT GUTENBERG',1)[0]
    tokens=re.findall(r'[^\W\d_]+',raw.lower())
    text=out/f.stem
    text.write_text(''.join(' '.join(tokens[j:j+24])+'\n' for j in range(22000,23536,24)))
    dest=text.with_suffix('.json')
    subprocess.run([exe,'cost',src/'books'/f.stem,text,dest],check=True,timeout=120)
    data=json.loads(dest.read_text());held=data['held']
    print(f.stem,data['indices'],held['unknown'],held['ends'],held['loss'],flush=True)
for d in sorted(p for p in main.iterdir()if p.name.isdigit()):
    dest=out/(d.name+'.json')
    subprocess.run([exe,'ground',headers/'16/model',d,dest],check=True,timeout=120)
    rows=json.loads(dest.read_text());orig=json.loads((d/'test/scores.json').read_text())['scores']
    err=max(abs(p[0]-x['sparse'][0])for p,(_,x)in zip(rows,orig,strict=True))
    assert err<1e-10
    print(d.name,err,*[-sum(math.log2(x[j])for x in rows)/len(rows)for j in (0,1)],flush=True)
