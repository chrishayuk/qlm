"""Read-only verification of original evidence, release transport and reverse refits."""
from metrics import *
from validate import verify,check
from reproduce import digest
from reverse_fit import streams
from costs import all_keys
def confirm_receipt(root,name,stage,binary):
    record=json.load(open(root/(name+'.'+stage+'.receipt')))
    assert record['status']==0 and record['binary']==digest(binary)
    assert record['input']==digest(root/(name+('.spec' if stage=='model' else '.model')))
    assert record['output']==digest(root/(name+'.'+stage))
def edition(k):
    d=ROOT/'x73'/k
    x=ROOT/'transport'/('build-'+k)
    archive=json.load(open(d/'reproduction.json'))
    assert set(archive)==set(groups(k))
    assert all(digest(f)==digest(ROOT/k/f.relative_to(x)) for f in (x/'src').rglob('*.rs'))
    total=co.Counter()
    for name,item in archive.items():
        assert json.load(open(d/(name+'.verified')))==item
        assert digest(x/'ug')==item['binary']
        for key,h in item['digests'].items():assert digest(d/(name+'.'+key))==h
        for stage in ['model','eval']:confirm_receipt(d,name,stage,x/'ug')
        assert list(read('x73/'+k,name,'spec'))==list(read(k,name,'spec'))[:4]
        for field,n in item['counts'].items():
            saved=streams(d/(name+'.'+field),field);base=streams(ROOT/k/(name+'.'+field),field)
            assert set(saved)==set(map(str,item['seeds']))
            assert saved=={s:base[s] for s in saved} and sum(q[0] for q in saved.values())==n
            total[field]+=n
        total['specs']+=4
    return total
def reverse(k,stage):
    d=ROOT/'reverse'/k
    total=co.Counter()
    for name in groups(k):
        record=d/(name+'.'+stage+'.verified')
        if not record.exists():continue
        a=json.load(open(record))
        assert a['binary']==digest(ROOT/k/'ug')
        assert list(read('reverse/'+k,name,'spec'))==list(reversed(list(read(k,name,'spec'))))
        confirm_receipt(d,name,'model' if stage=='fit' else 'eval',ROOT/k/'ug')
        for f,h in a['written'].items():assert digest(d/(name+'.'+f))==h
        for f,v in a['by_seed'].items():
            assert streams(d/(name+'.'+f),f)==v==streams(ROOT/k/(name+'.'+f),f)
        total.update(a['records']);total['groups']+=1
        total['specs']+=sum(1 for r in read(k,name,'spec'))
    return total
if __name__=='__main__':
    for task in sys.argv[1:] or ('original','edition','fit','evaluate'):
        print(task,flush=True)
        total=co.Counter()
        for k in all_keys:
            if task=='original':(check if k=='confirm' else verify)(ROOT/k)
            else:
                c=edition(k) if task=='edition' else reverse(k,task)
                print(k,dict(c),flush=True)
                total+=c
        if total:print('total',dict(total),flush=True)
