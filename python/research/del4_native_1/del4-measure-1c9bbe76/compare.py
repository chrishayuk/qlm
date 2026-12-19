import json,subprocess,sys,time,pathlib,statistics,re
from pathlib import Path
home=Path.home()/'chris-source'
old=home/'qlm-model-history/DEL3-B2Y'
new=home/'qlm-archive/experiments/delivery-2026-12-12/del3/b2y-mv16'
systems={'original':(old/'bin/qlm',old/'weights'),'current':(home/'qlm/qualify/engine-owner-20261219/main-1c9bbe7/qlm',new)}
def uniforms(s):
 return json.loads(subprocess.check_output(['awk','-v',f's={s}', 'BEGIN{srand(s);printf "[";for(i=0;i<800;i++){printf (i?",":"") "%.17g",rand()} printf "]"}']))
prompts=['Once upon a time','Lily and Tom went to the park.','One day, a little dog found a big red ball.']
reqs=[dict(prompt=p,max_tokens=200,ends=0,sample=dict(temperature=.8,top=20,uniforms=uniforms(s))) for p in prompts for s in range(1,4)]
data=''.join(json.dumps(r)+'\n' for r in reqs)
results=[]
for i in range(3):
 for k in (list(systems) if i%2==0 else list(reversed(systems))):
  cli,ck=systems[k]
  start=time.monotonic()
  r=subprocess.run(['/usr/bin/time','-l',cli,'run',ck],input=data,text=True,capture_output=True,timeout=90,check=False)
  elapsed=time.monotonic()-start
  print(r.returncode,r.stderr[:200],flush=True)
  Path(f'{k}-{i}.jsonl').write_text(r.stdout)
  header,*rows=map(json.loads,r.stdout.splitlines())
  assert len(rows)==9 and all('error' not in a and len(a['ids'])==200 for a in rows)
  v=dict(system=k,trial=i,engine=header['engine_revision'],checkpoint=header['checkpoint_id'],elapsed=elapsed,tokens_per_s=1800/elapsed,rss=int(re.search(r'(\d+)\s+maximum resident',r.stderr)[1]))
  print(v,flush=True)
  results.append(v)
  if not i and k=='original': base=rows
  print('identical',sum(a['ids']==b['ids'] and a['text']==b['text'] for a,b in zip(rows,base)),flush=True)
Path('timings.json').write_text(json.dumps(results,indent=2))
