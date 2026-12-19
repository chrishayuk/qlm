# Development observation only. Fixed text to each stock CLI, no learning or private model state.
from pathlib import Path
import json,subprocess,re
home=Path.home()/'chris-source'
b=home/'qlm-model-history/DEL3-B2Y'
systems=[(b/'bin/qlm',b/'weights'),(home/'qlm/qualify/engine-owner-20261219/main-1c9bbe7/qlm',home/'qlm-archive/experiments/delivery-2026-12-12/del3/b2y-mv16')]
cases=[]
for a,b in [('Lily','Tom'),('Lucy','Ben'),('Sam','Jack')]:
 for x,y in [(3,5),(2,7),(6,4),(8,3)]:
  for first,second in [(a,b),(b,a)]:
   for who in [a,b]:
    cases.append((f'Question: {first} has {x} apples. {second} has {y} apples. How many apples does {who} have?\nAnswer:',str(x if who==first else y)))
data=''.join(json.dumps(dict(prompt=p,max_tokens=12,ends=1))+'\n' for p,g in cases)
for i,(cli,ck) in enumerate(systems):
 r=subprocess.run([cli,'run',ck],input=data,text=True,capture_output=True,check=True,timeout=120)
 header,*rows=map(json.loads,r.stdout.splitlines())
 assert len(rows)==len(cases) and all('error' not in a for a in rows)
 out=[dict(prompt=p,gold=g,text=a['text'],ok=a['text'].split('\n')[0].strip()==g) for (p,g),a in zip(cases,rows)]
 Path(f'owners-{i}.json').write_text(json.dumps([header,out],indent=2))
 print(i,len(rows),sum(a['ok'] for a in out),sum(out[j]['ok'] and out[j+2]['ok'] for j in range(len(out)) if j%4<2),sum(out[j]['text']!=out[j+2]['text'] for j in range(len(out)) if j%4<2),out[:4],flush=True)
 if not i: old=out
 else: print('changed',sum(a!=b for a,b in zip(old,out)))
