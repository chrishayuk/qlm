"""Validate evidence links, worked traces and selected headline cells without fitting."""
from html.parser import HTMLParser
from pathlib import Path
import csv,json,re
class Inspector(HTMLParser):
    def __init__(self):
        super().__init__();self.ids=set();self.links=[];self.traces=0;self.tables=[];self.t=None
    def handle_starttag(self,tag,attrs):
        x=dict(attrs)
        if tag=='script':raise AssertionError('unexpected script')
        if 'id' in x:assert x['id'] not in self.ids;self.ids.add(x['id'])
        if tag=='a':self.links.append(x['href'])
        if tag=='details' and x.get('class')=='witness':self.traces+=1
        if tag=='table':self.t=[]
        if tag=='tr':self.t.append(0)
        if tag in ['td','th']:self.t[-1]+=1
    def handle_endtag(self,tag):
        if tag=='table':
            assert len(set(self.t))==1 and self.t[0]>0;self.tables.append(self.t);self.t=None
h=Inspector();h.feed(Path('REPORT.html').read_text());h.close()
for v in h.links:
    assert v[1:] in h.ids if v.startswith('#') else Path(v).exists(),v
assert h.traces==3 and len(h.tables)>=25
for f in ['REPORT.md','README.md']:
    for v in re.findall(r'\]\(([^()]+)\)',Path(f).read_text()):
        assert Path(v).exists(),v
for a in map(json.loads,open('runs/witness/case.model')):
    x,y=a['views']
    assert [i+1 for i,(p,q) in enumerate(zip(x['text'],y['text'],strict=True)) if p!=q]==[a['edit']]
    assert x['text'][a['pivot']-1]==y['text'][a['edit']-1]
    assert all(v['rows']['library'][-1]['result']==v['truth'] for v in [x,y])
def cell(name,conds,checks):
    found=[r for r in csv.DictReader(open('tables/'+name+'.csv')) if all(r[k]==str(v) for k,v in conds.items())]
    assert len(found)==1,(name,conds)
    assert all(found[0][k]==str(v) for k,v in checks.items()),(name,conds,checks)
cell('revision/scores',dict(rep=1,law='total',update=32,arm='grow',regime='long'),dict(hits=22512,n=23040,redirected=9336,revoke=22504))
cell('revision/scores',dict(rep=1,law='total',update=32,arm='grow',regime='relocate'),dict(hits=2142))
cell('invent/scores',dict(depth=4,count=16,test='long',arm='library'),dict(refs=2048,trace=2048))
cell('alias/perturb',dict(test='adjacent',arm='union'),dict(reference=1248))
cell('novel/match',dict(arm='uncorrelated_far'),dict(match=40))
for k in [0,1]:
    for arm,y in [('library',768),('strata',768 if k==0 else 21),('swapped',21)]:
        cell('twins/silent/scores',dict(k=k,labels=16,regime='standard',arm=arm),dict(refs=y,n=768))
cell('ports/scores',dict(law='derived',extra=12,arm='revise',regime='long'),dict(hits=1536,removed=1536))
cell('share/scores',dict(test='remap',law='total',samples=64,method='trust'),dict(wrong=95160))
cell('history/loss',dict(kind='iid',law='total',start=4,target='any'),dict(ref=375593,n=1769472))
cell('power/times',dict(run='model',panel='all'),dict(decisions=4608,slots=26562206))
cell('drift/scores',dict(case='mixed',arm='adaptive'),dict(total=36864,exact=32427))
for arm,y in [('tree',1252),('trigram',4078)]:
    cell('words/scores',dict(fit='words-2000-65536',book='pride_and_prejudice',arm=arm),dict(hits=y))
cell('choice/gains',dict(book='moby_dick',group=16,policy='maximum'),dict(prior=2307,full=2216))
cell('bridge/transfer',dict(test='long',depth=4,count=16,arm='library'),dict(refs=1024,trace=0))
for arm,y in [('both',1488),('two',48),('flat_wide',1008),('random',144)]:
    cell('grow/scores',dict(world='shift',regime='long',labels=16,arm=arm),dict(refs=y,n=1536))
for arm,y in [('split',1280),('both',64)]:
    cell('joint/scores',dict(train='repeated',regime='long',test='repeated',labels=16,arm=arm),dict(refs=y,n=1280))
print('Verified',len(h.links),'links,',len(h.tables),'tables,',h.traces,'worked cases and headline measurements')
