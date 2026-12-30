"""Build portable HTML and Markdown from the research chapters and verified tables."""
import csv,html,re,math
from pathlib import Path
import markdown
from costs import generate
from programs import viewer
viewer()
out=Path('report')
def doc(name):return (out/(name+'.md')).read_text().strip()
def render(s):
    return markdown.markdown(s,extensions=['tables','fenced_code','sane_lists','toc'],output_format='html5')
def score(d):
    return list(csv.DictReader(open('tables/'+d+'/scores.csv')))
def chart():
    rows=score('dose')
    data={arm:[(int(r['per_family'])*2,int(r['both'])/2304) for r in rows if r['arm']==arm] for arm in ['bank','empty']}
    label={'bank':'With prior programs','empty':'From empty'}
    parts=['<figure><figcaption><b>Do prior programs reduce target supervision?</b><span>Intended reference accuracy · same 2,304 held cases at each exposure</span></figcaption><svg role="img" aria-label="Accuracy curves with six revision passes. With sixteen target labels prior programs score 81.8 percent. The empty learner at ninety-six scores 59 percent." viewBox="0 0 740 340" xmlns="http://www.w3.org/2000/svg">']
    xx=lambda n:64+535*math.log(n/4)/math.log(24)
    yy=lambda y:275-y*245
    for i in range(5):
        y=yy(i/4)
        parts.append(f'<line x1="62" y1="{y}" x2="613" y2="{y}" stroke="#d8e2df"/><text x="49" y="{y+5}" text-anchor="end">{i*25}%</text>')
    for n,_ in data['bank']:
        parts.append(f'<text x="{xx(n)}" y="300" text-anchor="middle">{n}</text>')
    parts.append('<text x="340" y="330" text-anchor="middle">Target examples across both families · log scale</text>')
    for name,color in [('bank','#006b61'),('empty','#97461f')]:
        line=' '.join(f'{xx(n):.1f},{yy(v):.1f}' for n,v in data[name])
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{line}"/>')
        for n,v in data[name]:
            x,y=xx(n),yy(v)
            if name=='bank':parts.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}"/>')
            else:parts.append(f'<rect x="{x-4}" y="{y-4}" width="8" height="8" fill="{color}"/>')
            parts.append(f'<text x="{x}" y="{y-12}" text-anchor="middle" style="fill:{color}">{100*v:.1f}</text>')
        y=yy(data[name][-1][1])
        line1,line2=('With prior','programs') if name=='bank' else ('From empty','')
        parts.append(f'<text x="618" y="{y+2}" style="fill:{color};font-weight:bold">{line1}<tspan x="618" dy="18">{line2}</tspan></text>')
    parts.append('</svg><small>Each prior bank costs 240 source demonstrations. The advantage is local to the new population.</small></figure>')
    return ''.join(parts)
def stress():
    rows=[r for r in score('stress') if r['arm']=='bank' and r['varied']=='True' and r['regime'] in ['plain','mark','seven']]
    s='<figure><figcaption><b>A learned invariance has a boundary</b><span>Varied training · 1,728 controlled story queries</span></figcaption>'
    for k,t in [('plain','Usual input'),('seven','Seven extra nodes'),('mark','Root token renamed')]:
        v=int(next(r['refs'] for r in rows if r['regime']==k))
        s+=f'<div class="bars"><span>{t}</span><div><i style="width:{100*v/1728:.4f}%;background:{"#a24c25" if k=="mark" else "#006b61"}"></i></div><strong>{v:,}</strong></div>'
    return s+'<small>Changing the marker leaves the query at the same address and preserves all edges.</small></figure>'
def gate():
    return '''<figure><figcaption><b>One graph in the first mixed environment</b><span>FUSE · seed 16250000 · exact logged root predicate</span></figcaption><div class="gate"><b>Read current value</b><em>Equals 4711?</em></div><div class="fork"><div><small>Yes · second import</small><b>Story branch</b><span>72 / 72 correct</span><span>0 after removal</span></div><div><small>No · first import</small><b>Symbolic branch</b><span>71 / 72 correct</span><span>0 after removal</span></div></div><small>Labels describe the branches after evaluation. The counts are family totals. The learner sees anonymous values. Only 2 of 24 environments show selective removals in both directions.</small></figure>'''
sections=[doc(k) for k in ['00-summary','01-design','02-repair','03-structure','04-growth','05-editor','06-transfer','07-limits']]
sections.extend(['\n\n'.join([doc('08-cost-head'),generate(),doc('08-cost-tail')]),doc('09-answers')])
md='\n\n'.join(sections)+'\n'
Path('REPORT.md').write_text(md);Path('SUMMARY.md').write_text(sections[0]+'\n')
body=render(md)
body=body.replace('<table>','<div class="table" tabindex="0"><table>').replace('</table>','</table></div>')
titles=re.findall(r'<h2 id="([^"]+)">(.+?)</h2>',body)
labels=['Executive summary','Design and limits','Locating faults','Shared histories','Growing a library','Learning a program','Transfer and repair','Compute and samples','Ordinary English','Cost and verification','Architecture decision']
assert len(titles)==len(labels),(len(titles),titles)
toc=''.join(f'<a href="#{i}"><span>{idx:02d}</span>{label}</a>' for idx,((i,t),label) in enumerate(zip(titles,labels,strict=True)))
for needle,block in [('At eight labels per family',chart()),('Every denominator is 1,728.',stress()),('This striking example',gate())]:
    key='<p>'+needle;assert body.count(key)==1,key;body=body.replace(key,block+key)
body=body.replace('<h2 id="1-','</section><h2 id="1-',1)
assert body.count('</section>')==1
page=('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="color-scheme" content="light"><title>QLM · Can a graph learn what to change?</title><style>'+ (out/'style.css').read_text()+'</style></head><body id="top"><a href="#main" class="skip">Skip to research</a><div class="page"><aside><a class="brand" href="#top">QLM <span>RESEARCH</span></a><div class="series">UNIVERSAL GRAPH<br>RUN 03 / DEC 2026</div><nav aria-label="Contents">'+toc+'</nav><div class="files"><a href="examples/graphs.html">Explore learned graphs</a><a href="README.md">Reproduction guide</a><a href="receipts/confirmation.txt">Verification receipt</a><a href="report/LEDGER.md">Research ledger</a><a href="REPORT.md">Markdown edition</a></div></aside><main id="main"><section><div class="issue">STRUCTURAL ACQUISITION &nbsp; / &nbsp; RUN 03</div>'+body+'<footer><a href="#top">Back to the summary ↑</a><span>QLM · Universal Graph · Run 3</span></footer></main></div></body></html>')
Path('REPORT.html').write_text(page)
print('Report',len(titles),'chapters including summary,',body.count('<table>'),'tables,',len(page),'characters')
