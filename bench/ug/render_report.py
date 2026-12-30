"""Assemble the morning report and optional offline reading edition."""
from pathlib import Path
import csv, html, re
import markdown
here = Path(__file__).parent
def rows(name):
    with (here/'tables'/name).open() as f:
        return list(csv.DictReader(f))
def panel(title,labels,groups,note):
    legend=''.join(f'<span><b class="ink{i}"></b>{html.escape(label)}</span>' for i,label in enumerate(labels))
    lines=[]
    for name,values in groups:
        bars=[]
        for i,x in enumerate(values):
            assert 0<=x<=100
            bars.append(f'<div class="bar"><div class="track"><div class="ink{i}" style="width:{x:.4f}%"></div></div><span><span class="read">{html.escape(labels[i])} </span>{x:.1f}%</span></div>')
        lines.append(f'<div class="group"><strong>{html.escape(name)}</strong><div>{"".join(bars)}</div></div>')
    return f'<figure><h4>{html.escape(title)}</h4><div class="legend">{legend}</div>{"".join(lines)}<figcaption>{html.escape(note)}</figcaption></figure>'
def figures():
    f={(r['group'],r['metric']):float(r['mean']) for r in rows('flat.csv') if r['part']=='paired' and r['mode']=='plain'}
    s=panel('Which symbols actually control a write?', ['Correct answer','Exact history','Complete rule'],
        [(str(n)+' of 32',[f['vary-'+str(n),k] for k in ('hit','trace','identity')]) for n in [0,2,8,16,32]],
        'Number of demonstrations with independently varied partners. Answers and histories are measured on paired examples. Rule recovery counts fits. All five conditions use the same 64 seeds.')
    q={(r['law'],r['method'],int(r['budget'])):float(r['empty']) for r in rows('questions.csv')}
    t=panel('When did the last explanation fail?', ['Only current disagreement','New predicted effect','Random'],
        [(str(n)+' labels',[q['local',m,n] for m in ('active','novel','random')]) for n in [3,4,6,8,12]],
        'Local exception, 96 populations. A higher fraction means more contradictions detected. No replacement computation was learned.')
    r={int(a['k']):a for a in rows('composition.csv') if a['family']=='vary-16'}
    v=panel('A successful combination can erase earlier behaviour',['Mixed episodes','Original episodes after combination','Sources with conflicting order'],
        [(str(n)+' sources',[float(r[n][m]) for m in ('right','retained','origin_conflict')]) for n in [2,4,8]],
        'Answer accuracy for the 16-variation models. Every source scored 100% before combination. The number of groups falls from 32 to 8.')
    return {7:s,8:t,9:v}
def folding():
    cases={(r['case'],int(r['prefix'])):r for r in rows('fold.csv') if r['method']=='wide' and r['case'] in ('echo','adjacent')}
    fields=['Conflicting operators','Histories in either order','Peak with immediate reuse','Peak with delayed reuse']
    lines=['<details><summary>Inspect all seven conflict levels</summary><div class="tablewrap"><table><thead><tr>']
    lines.extend('<th scope="col">'+x+'</th>' for x in fields)
    lines.append('</tr></thead><tbody>')
    for n in [0,1,4,8,9,10,12]:
        first=cases['adjacent',n];last=cases['echo',n]
        assert first['mean_paths']==last['mean_paths']
        vals=[n,first['mean_paths'],first['max_states_layer'],last['max_states_layer']]
        lines.append('<tr>'+''.join(f'<td>{int(float(x)):,}</td>' for x in vals)+'</tr>')
    lines.append('</tbody></table></div><p>Maximum states at any one step in a 24-event graph, over four dictionaries. Both orders use the same 4,096 programs.</p></details>')
    return ''.join(lines)
def assemble():
    parts=sorted((here/'report').glob('*.md'))
    raw=[p.read_text().strip() for p in parts]
    assert len(raw)==13
    body='\n\n'.join(raw)+'\n'
    (here/'REPORT.md').write_text(body)
    figures_by_section=figures()
    index=[];sections=[]
    for i,text in enumerate(raw):
        title=re.search(r'^## (.+)$',text,re.M)[1]
        index.append(f'<a href="#s{i}">{html.escape(title)}</a>')
        chunk=markdown.markdown(text,extensions=['tables','fenced_code','sane_lists'])
        chunk=chunk.replace('<table>','<div class="tablewrap"><table>').replace('</table>','</table></div>')
        if i==6:
            start='<p>The last two cases'
            assert start in chunk
            chunk=chunk.replace(start,folding()+start)
        if i in figures_by_section:
            needle={7:'<h3>Independent construction',8:'<h3>A narrower exception',9:'<h3>Where combining'}[i]
            assert needle in chunk
            chunk=chunk.replace(needle,figures_by_section[i]+needle)
        sections.append(f'<section id="s{i}">{chunk}<a class="top" href="#index">Back to contents ↑</a></section>')
    doc='''<!doctype html><html lang="en-GB"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Can a graph learn what to compute? · QLM research</title><style>'''+(here/'reading.css').read_text()+'''</style>
<body><div class="shell"><nav id="index" aria-label="Contents"><strong>QLM · RESEARCH</strong>'''+''.join(index)+'''<hr><a href="REPRODUCE.md">Reproduce the studies</a><a href="REPORT.md">Markdown report</a></nav><main>'''+''.join(sections)+'''</main></div></body></html>'''
    for link in re.findall('href="([^"]+)"',doc):
        assert ('id="'+link[1:]+'"' in doc if link.startswith('#') else (here/link).is_file()),link
    assert doc.count('<table>')==1+len(re.findall(r'^\|:?-+',body,re.M))
    (here/'REPORT.html').write_text(doc)
    print(len(parts),'sections',doc.count('<table>'),'tables',doc.count('<figure>'),'comparisons')
if __name__=='__main__': assemble()
