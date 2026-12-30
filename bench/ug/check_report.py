from html.parser import HTMLParser
from pathlib import Path
import re
class Check(HTMLParser):
    def __init__(self):
        super().__init__()
        self.stack=[];self.ids=set();self.cells=[];self.rows=[]
        self.tables=0;self.titles=0;self.figures=0
    def handle_starttag(self,tag,attrs):
        assert tag not in {'iframe','object','script','embed'}
        for k,v in attrs:
            if k=='href' and not v.startswith('#'):assert Path(v).is_file()
            if k=='id':
                assert v not in self.ids
                self.ids.add(v)
        if tag not in {'hr','meta','br','link','img'}: self.stack.append(tag)
        if tag in {'td','th'}:self.cells.append(tag)
        if tag=='tr':self.cells=[]
        if tag=='table':self.rows=[];self.tables+=1
        if tag=='h2':self.titles+=1
        if tag=='figure':self.figures+=1
    def handle_endtag(self,tag):
        if tag=='tr':self.rows.append(len(self.cells))
        if tag=='table':assert len(set(self.rows))==1,self.rows
        assert self.stack.pop()==tag,tag
x=Check()
doc=Path('REPORT.html').read_text()
x.feed(doc)
assert not x.stack and x.titles==13 and x.figures==3 and x.tables==20
assert all(t in x.ids for t in re.findall('href="#([^"]+)"',doc))
assert Path('REPORT.md').read_text()=='\n\n'.join(f.read_text().strip() for f in sorted(Path('report').glob('*.md')))+'\n'
for filename in ['README.md','REPORT.md','REPRODUCE.md']:
    for relative in re.findall(r'\]\(([^)]+)\)',Path(filename).read_text()):
        assert Path(relative).is_file(),(filename,relative)
print('Reports verified. Local links, Markdown assembly, HTML structure and column counts checked.')
