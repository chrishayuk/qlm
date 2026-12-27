"""Controlled declared-symbol fixture. See PLAN for the supplied convention."""
from run import *
import gzip
books=['pride_and_prejudice','frankenstein','moby_dick']
root=out/'vocab'
root.mkdir()
def launch(label,probe,docs,lexical=True):
    write(d/(label+'.json'),docs)
    argv=[fit,base,probe,label+'.json',label,'24','4','4','5200000','104000000']
    if lexical:argv.append('--lexical')
    with (d/(label+'.fit')).open('wb') as f,(d/(label+'.trace')).open('wb') as g:
        p=subprocess.run(argv,cwd=d,stdout=f,stderr=g,timeout=120)
    if label=='refusal':
        assert p.returncode and 'answer outside observed forms' in (d/'refusal.trace').read_text()
        return
    assert not p.returncode
    return json.loads((d/(label+'.fit')).read_text())
for i,book in enumerate(books):
    base=out/'books'/book/'model'
    d=root/book
    d.mkdir()
    anchor=launch('probe','-',[])['fit']['symbols'][0]
    launch('bare','-',[],False)
    docs=[]
    for r in rows(236501+i,range(5),'first','distinct'):
        if len(r['prompt'].split())<2:r['answer']=anchor
        docs.append(r)
    launch('refusal','bare',docs,False)
    controls=list(rows(226502+i,[2,2],'first','distinct'))
    contrast=[dict(prompt=anchor+' '+a['prompt'].split()[-1],answer=anchor) if j==0 else dict(prompt=a['answer']+' '+anchor,answer=a['answer']) for j,a in enumerate(controls)]
    for key,m in [('plain',[]),('same',controls),('contrast',contrast)]:
        result=launch(key,'probe',docs+m)
        print(book,key,result['fit']['expansions'],bool(result['checkpoint']),flush=True)
write(root/'seal.json',{str(p.relative_to(root)):digest(p) for p in root.rglob('*') if p.is_file()})
for i,book in enumerate(books):
    d=root/book
    anchor=json.loads((d/'probe.fit').read_text())['fit']['symbols'][0]
    prompts=[r['prompt'] for r in rows(798132+i,[1]*32+[2,3,6,9,11,12,18,24]*4,'first','distinct')]
    prompts +=[anchor+' '+' '.join(p.split()[1:]) for p in prompts[32:]]
    write(d/'held.json',prompts)
    req=''.join(json.dumps(dict(prompt=p,max_tokens=0,distribution=True))+'\n' for p in prompts).encode()
    for key in ['plain','same','contrast']:
        if not (d/key).is_dir():continue
        def predict():return subprocess.run([cli,'run',key],input=req,stdout=subprocess.PIPE,cwd=d,timeout=90).stdout
        raw=predict()
        assert raw==predict()
        (d/(key+'.gz')).write_bytes(gzip.compress(raw,mtime=0))
        records=[]
        for j,(p,line) in enumerate(zip(prompts,raw.splitlines()[1:],strict=True)):
            item=json.loads(line)
            if 'error' in item:
                records.append([0,0,1])
                continue
            a=item['distribution']
            assert a['replay_equal']
            t=a['evidence']['decisions'][0]['terms']
            best=max(range(len(a['log_probs'])),key=a['log_probs'].__getitem__)
            y=anchor if j<32 else p.split()[0]
            records.append([int(best<len(a['vocab']) and a['vocab'][best]==y),int(t['reads']==([] if j<32 else [0])),0])
        scores=[[sum(col) for col in zip(*records[j:j+32])] for j in range(0,96,32)]
        print(book,key,anchor,scores,flush=True)
        write(d/(key+'.scores'),scores)
for f,h in json.loads((root/'seal.json').read_text()).items():assert digest(root/f)==h
