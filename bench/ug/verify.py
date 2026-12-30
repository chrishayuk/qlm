import pathlib as pl,sys,json,hashlib,statistics as st
def digest(file):return hashlib.sha256(file.read_bytes()).hexdigest()
def check(root):
    freeze=json.loads((root/'freeze.json').read_text())
    for k,h in freeze['digests'].items(): assert digest(root/k)==h
    for k,h in json.loads((root/'models.json').read_text()).items(): assert digest(root/k)==h
    count=0
    for g in freeze['groups']:
        def file(s):return root/(g+'.'+s)
        def rows(s):
            with file(s).open() as fd:
                for l in fd:yield json.loads(l)
        for v in ['model','eval','replay']:
            receipt=json.loads(file(v+'.receipt').read_text())
            assert receipt['status']==0 and digest(file(v))==receipt['output']
            assert receipt['binary']==freeze['digests']['ug']
            assert receipt['input']==digest(file('spec' if v=='model' else 'model'))
        seen=set()
        for t,f in zip(rows('model'),rows('fit'),strict=True):
            assert t['mode']==f['mode'] and t['spec']==f['spec']
            seen.add((t['spec']['seed'],t['mode'],f['id']))
        assert len(seen)==sum(len(s['modes']) for s in rows('spec'))
        obs=set()
        for x,y in zip(rows('eval'),rows('replay'),strict=True):
            for a in (x,y):
                del a['exec_us'];del a['score']['us']
            assert x==y
            key=(x['seed'],x['mode'],x['id'])
            assert key in seen
            assert len(x['pred'])==x['score']['n']
            assert (*key,x['part']) not in obs
            obs.add((*key,x['part']));count+=1
        assert len(obs)==len(seen)*{'dense':3,'loop':7,'adapt':2,'path':2}[g.split('-')[0]]
    print(f'{len(freeze["groups"])} groups, {count} comparisons identical excluding timing')
if __name__=='__main__':check(pl.Path(sys.argv[1]))
