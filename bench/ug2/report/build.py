"""Assemble a local research report. All trace values are saved Rust output."""
from pathlib import Path
from html import escape
from string import Template
import json,re,markdown
folder=Path('report')
def read(f):return (folder/f).read_text()
def tag(i):return str(i) if i else '∅'
def fold(case):
    seed=case['seed'];edit=case['edit'];pivot=case['pivot'];start=case['start']
    models=['library','union'];names=['Pruned','Unpruned']
    cols={}
    def symbol(x):
        return 's'+str(cols.setdefault(x,len(cols)+1))
    original=case['views'][0]['text']
    for t in original:symbol(t)
    summary=[]
    parts=[]
    for v in case['views']:
        title='After edit' if v['changed'] else 'Original'
        rows=v['rows']
        body=[]
        for k,name in zip(models,names):
            answer=rows[k][-1]['result']
            state='agrees' if answer==v['truth'] else 'differs'
            summary.append((answer,state))
            trace=' '.join(f'<span class="item"><small>op {t["op"]}</small> → {tag(t["result"])}</span>' for t in rows[k])
            body.append(f'<tr><td>{name}</td><td>{trace}</td><td class="{state}">{tag(answer)} · {state}</td></tr>')
        positions=[]
        for i,t in enumerate(v['text'],1):
            cls='edit' if i==edit else ('pivot' if i==pivot else ('result' if i==v['truth'] else ''))
            positions.append(f'<span class="cell {cls}"><small>{i}</small>{symbol(t)}</span>')
        parts.append(f'''<h4>{title} · expected occurrence {tag(v['truth'])}</h4>
        <div class="scroll"><table class="trace"><thead><tr><th>Graph</th><th>Operation → position reached from {start}</th><th>Output</th></tr></thead><tbody>{''.join(body)}</tbody></table></div>
        <details class="words"><summary>Inspect {len(v['text'])} symbols in order</summary><div class="symbols">{''.join(positions)}</div></details>''')
    return f'''<details class="witness"><summary>Seed {seed} · edited outputs {tag(summary[2][0])} and {tag(summary[3][0])}</summary>
    <p>Start at {start}. Change <b>position {edit}</b> from {symbol(original[edit-1])} to {symbol(original[pivot-1])}, matching position {pivot}. The orange cell is the edit. Blue marks the origin of the final search and green marks the expected answer when distinct.</p>{''.join(parts)}</details>'''
rows=[json.loads(x) for x in Path('runs/witness/case.model').read_text().splitlines()]
assert len(rows)==3
traces='<section class="examples"><h3>Inspect three saved traces</h3><p>Each step shows the operation index and resulting occurrence. A missing result is ∅. Symbols are numbered by first appearance in the original case. Both views use that numbering. Nothing is re-predicted by this page.</p>'+''.join(fold(x) for x in reversed(rows))+'''<p>0 moves left and 1 moves right. 3 and 5 scan left and right for the first equal token. 7 and 21 move left and right respectively and test one position farther in the direction of travel.</p></section>'''
src='\n\n'.join(x.read_text().strip() for x in sorted(folder.glob('[0-9][0-9]-*.md')))+'\n'
src=src.replace('](../','](').replace('](LEDGER.md)','](report/LEDGER.md)').replace('<!--COSTS-->',read('costs.inc'))
Path('REPORT.md').write_text(src.replace('<!--TRACE-->',''))
md=markdown.Markdown(extensions=['tables','toc','fenced_code'],extension_configs={'toc':{'toc_depth':'1-1'}})
doc=md.convert(src).replace('<table>','<div class="scroll"><table>').replace('</table>','</table></div>').replace('<!--TRACE-->',traces)
nav=md.toc.replace('Can QLM learn which computation to run?','Executive summary')
assert 'Seed 410002' in doc
page=Template(read('page.txt')).substitute(doc=doc,nav=nav,css=read('style.css'))
Path('REPORT.html').write_text(page)
