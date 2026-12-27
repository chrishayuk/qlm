"""Independent checks of frozen predictions and paired whole-story uncertainty. No training."""
import sys,math,json,random,statistics
from pathlib import Path
b=Path(sys.argv[1])
def read(p):return [json.loads(s)for s in p.read_text().splitlines()]
def mean(s):return statistics.mean(s)
def interval(v):
    # Shared bootstrap draws preserve pairing between models and levels.
    rng=random.Random(3272026)
    values=sorted(sum(v[i] for i in rng.choices(range(256),k=256))/256 for _ in range(5000))
    return [mean(v),values[124],values[4874]]
def chunks(v):
    assert len(v)==12288
    return [sum(v[i:i+48])/48 for i in range(0,12288,48)]
def mean_vectors(v):return [sum(row)/len(row) for row in zip(*v,strict=True)]
def audit_graph():
    raw=(b/'graph/test.full').read_bytes()
    assert raw==(b/'graph/test.reverse').read_bytes()
    assert (b/'graph/other_test.full').read_bytes()==(b/'graph/other_disjoint_test.full').read_bytes()
    words=[s.split()for s in (b/'data/test.txt').read_text().splitlines()]
    pairs=read(b/'graph/test.full')
    for j,(x,y) in enumerate(zip(pairs,read(b/'graph/test.cut'),strict=True)):
        d,t,h,short,direct,residue,tags,rep,paths=x
        w=words[d];ids=list(dict.fromkeys(w[:t+1]))
        assert (d,t,h,rep)==(j//48,16+j%48,ids.index(w[t]),w[t-1] in w[:t-1])
        assert x[:4]==y[:4] and not any(y[8]) and not any(y[6])
        for k,p in enumerate(paths):
            other={v[2] for i,l in enumerate(paths)if i!=k for v in l}
            assert tags[k]==(1+int(len(p)>1)+2*any(v[2]in other for v in p) if p else 0)
            assert abs(residue[k]-(.125 if p else 1.))<1e-10
    return pairs
paths=audit_graph()
matched=[int(t)for t in ''.join((b/'data/overlap').read_text().splitlines())]
assert len(paths)==len(matched)==12288
def independent(row,model):
    g,new,out,p,tags,weak,loss=row
    w=model['graph'][g];z=model['novelty'][g]
    a=sum(x>0 for x in tags)
    state=3 if max(tags)>=3 else min(2,a)
    aa=model['group_gain'][g][state]>=0
    bb=[model['read_gain'][k][v]>=0 for k,v in enumerate(tags)]
    for j in range(11):
        coupled=j in (7,8,10)
        weights=model[{0:'memory',7:'coupled_memory',8:'coupled',10:'coupled'}.get(j,'graph')][g]
        select=[True]*8
        if j in (2,3):select=[j==3 and aa]*8
        if j in (4,5,6):select=[(not v if j==5 else v and (j==4 or aa))for v in bb]
        mass,outside=weak if j in (9,10)else (p[0],out)
        q=math.fsum(x*p[i if i<7 or select[i-7] else 3] for i,x in enumerate(weights)if i)
        expected=(q+weights[0]*mass if coupled else (z*mass/outside if new else (1-z)*(q+weights[0]*p[0]/(1-out))))
        assert abs(math.log2(expected)+loss[j][0])<1e-9
        assert abs((weights[0]*outside if coupled else z)-loss[j][1])<1e-12
    if not new:assert loss[1]==loss[9]
def one(file):
    header,*rows=read(file);model=header['fit'];summary=header['scores']
    assert len(rows)==12288 and len(model['novelty'])==8
    for j,r in enumerate(rows):
        assert r[4]==paths[j][6]
        independent(r,model)
    labels=['memory','graph','cut','group','individual','inverted','combined','coupled_mem','coupled','weak_new','weak_coupled']
    for j,k in enumerate(labels):
        assert abs(mean(x[6][j][0]for x in rows)-summary[k][0])<1e-10
    if 'actual_cut' in header:assert abs(header['actual_cut']['graph'][0]-summary['cut'][0])<1e-10
    gains=[[x[6][0][0]-x[6][1][0],x[6][1][0]-x[6][3][0],x[6][1][0]-x[6][4][0],x[6][7][0]-x[6][8][0],x[6][8][0]-x[6][1][0]]for x in rows]
    return header,list(map(list,zip(*gains)))
levels=[64,256,1024,4096,16384]
gains=[];all_results={}
for size in levels:
    bundle=[one(p)for p in sorted((b/'runs').glob(f'{size}-*.jsonl'))]
    assert len(bundle)==(1 if size==16384 else 3)
    vectors=[mean_vectors(v)for v in zip(*(g for h,g in bundle))]
    raw=vectors[0];story=chunks(raw);gains.append(story)
    stats={k:mean_vectors([h['scores'][k]for h,g in bundle])for k in bundle[0][0]['scores'] if isinstance(bundle[0][0]['scores'][k],list)}
    result=dict(size=size,types=mean(h['types']for h,g in bundle),words=mean(h['words']for h,g in bundle),new=mean(h['scores']['new']for h,g in bundle),gain=interval(story),wins=sum(x>0 for x in story),scores=stats,per_order=[mean(g[0])for h,g in bundle],strata=[mean(x for x,m in zip(raw,matched)if m==s)for s in (0,1)],active=mean(h['scores']['active']for h,g in bundle))
    if size==16384:
        result.update(transfer=bundle[0][0]['transfer'],contrasts=[interval(chunks(v))for v in vectors[1:]],training=bundle[0][0]['calibration'])
    all_results[str(size)]=result
    print(size,'loss',*[round(stats[k][0],6)for k in ['memory','graph','cut','group','individual']],'gain',*[round(v,6)for v in result['gain']],'wins',result['wins'],'new',result['new'])
all_results['matched']=sum(matched)
all_results['endpoint_delta']=interval([y-x for x,y in zip(gains[0],gains[-1])])
print('change from first size',all_results['endpoint_delta'])
print('final contrasts',result['contrasts'])
print('transfer',result['transfer'])
(b/'curve.json').write_text(json.dumps(all_results,indent=1)+'\n')
