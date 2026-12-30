"""Render logged Rust models, interventions and outputs verbatim or as a syntax listing."""
from pathlib import Path
import json
def sample(folder,stem):
    def first(ext):return json.loads(next(open(Path('runs')/folder/(stem+'.'+ext))))
    return first('model'),first('eval')
def dump(name,**fields):Path('examples',name+'.json').write_text(json.dumps(fields,indent=2,sort_keys=True,ensure_ascii=False)+'\n')
def fmt(c,words=None):
    def path(p):return ' '.join(map(str,p)) or 'here'
    def guard(t):
        if t=='Always':return 'always'
        if 'Present' in t:return 'exists('+path(t['Present'])+')'
        p,v=t['Is'];label=repr(words[v-1]) if words and v else str(v)
        return 'value('+path(p)+') = '+label
    def body(seq):
        result=[]
        for x in seq:
            if 'Move'in x:result.append(str(x['Move']))
            elif 'Iter'in x:
                q=x['Iter'];result.append('repeat '+str(q['step'])+' until '+('' if q['positive'] else 'no ')+guard(q['check']))
            elif 'Cond'in x:
                t,l,r=x['Cond'];result.append('if '+guard(t)+' then ['+body(l)+'] else ['+body(r)+']')
            else:raise ValueError(x)
        return '  '.join(result) or 'stay'
    return '\n'.join(body([x]) for x in c)
def listing(name,c,w=None):Path('examples',name+'.txt').write_text(fmt(c,w)+'\n')
a,b=sample('locate','repairs')
dump('01-locate',source='locate/repairs, row 1',spec=a['spec'],old=a['old'],all=a['fits']['all'],screened=a['fits']['joint'],assessed=b)
a,b=sample('meta','patterns')
dump('02-meta',source='meta/patterns, row 1',captures=a['bank'])
a,b=sample('iterate','length')
dump('03-iterate',source='iterate/length, row 1',lex=a['lex']['words'],before=a['source']['first'],updates=a['runs']['progress'],test=[row for row in b['regimes'] if row['name']=='combined'])
a,b=sample('evolve','tape')
m=a['models'][0]
assert m['arm']=='ordered'
dump('04-evolve',source='evolve/tape, row 1',lex=a['lex']['words'],before=[],after=m['code'],updates=m['log'],evidence=[dict(name=row['name'],surface=row['text'],intended=row['target'][0],selected=[v['picks'][0] for v in row['panels'][0]]) for row in b['scores']])
listing('04-evolve',m['code'],a['lex']['words'])
a,b=sample('remap','recode')
i=next(i for i,x in enumerate(a['trials']) if x['kind']=='long' and x['n']==16 and x['arm']=='blind')
dump('05-remap',source='remap/recode, row 1',bank=a['school']['bank'],binding=a['trials'][i],score=b['results'][i])
a,b=sample('adapt','adapt')
j=a['jobs'][1];assert j['kind']=='cross'
dump('06-adapt',source='adapt/adapt, row 1, job 2',attempt=j,results=b[1])
for k in ['start','end']:listing('06-'+k,j['history'][k])
a,b=sample('fuse','fuse')
j=a['rounds'][0];assert j['arm']=='bank'
dump('07-fuse',source='fuse/fuse, row 1',bank=a['school']['bank'],attempt=j,results=[dict(name=p['regime'],targets=p['target'],**p['trials'][0]) for p in b])
listing('07-fuse',j['code'])
for i,t in enumerate(j['imports'],1):listing('07-import-'+str(i),t['code'])
a,b=sample('stress','challenge')
dump('08-stress',source='stress/challenge, row 1',training=[u for u in a['fits'] if u['run']['arm']=='bank'],results=b)
print('Eight first-row exhibits rendered from the archived Rust outputs.')
