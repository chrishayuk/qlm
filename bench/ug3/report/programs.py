"""Read-only syntax viewer. It never interprets a graph, predicts or selects a program."""
from pathlib import Path
from html import escape
import json
def get(name):return json.loads(Path('examples',name+'.json').read_text())
def viewer():
    e=get('04-evolve');a=get('06-adapt');f=get('07-fuse')
    def path(p,names):return ' → '.join(names[q] for q in p) or 'here'
    def test(x,names,words):
        if x=='Always':return 'Always'
        if 'Present' in x:return 'Present · '+path(x['Present'],names)
        p,i=x['Is']
        return 'Value at '+path(p,names)+' = '+(escape(repr(words[i-1])) if words and i else str(i))
    def listing(code,names,words=(),scope='',mark=None):
        if not code:return '<div class="step stay">Keep the current address</div>'
        result=[]
        for j,x in enumerate(code):
            index=scope+str(j)
            tag=f'<span class="ix">{index}</span>'
            if 'Move' in x:
                label='Follow <b>'+names[x['Move']]+'</b>'
            elif 'Iter' in x:
                t=x['Iter'];condition=test(t['check'],names,words)
                if not t['positive']:condition='false ('+condition+')'
                label='Repeat <b>'+names[t['step']]+'</b> until '+condition
            else:
                cond,yes,no=x['Cond']
                label='<details open><summary>Test · '+test(cond,names,words)+'</summary>'
                for k,side,seq in [('Y','Yes',yes),('N','No',no)]:
                    child=listing(seq,names,words,index+k+'.',mark)
                    label+=f'<div class="side {k}"><small>{side}</small>{child}</div>'
                label+='</details>'
            style='step changed' if index==mark else 'step'
            result.append(f'<div class="{style}">{tag}<div>{label}</div></div>')
        return ''.join(result)
    def table(headers,rows):
        return '<div class="table"><table><thead><tr>'+''.join(f'<th>{h}</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{v}</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'
    names=['Left','Right','Previous equal','Next equal']
    cols=['Column '+str(i) for i in range(4)]
    log=[]
    for i,x in enumerate(e['updates'],1):
        q=x['proposed'];symbols=[]
        for u in q['write']:
            if 'Move' in u:symbols.append(names[u['Move']])
            else:symbols.append('Repeat '+names[u['Iter']['step']])
        g=test(q['cond'],names,e['lex'])
        if not q['yes']:g='Otherwise · '+g
        log.append([i,f"{x['before']} → {x['after']} / {x['n']}",f"[{q['low']}, {q['high']})",g,' → '.join(symbols)])
    change=a['attempt']['history']
    assert change['log'][0]['proposed']['at']==[[6,False]]
    block='<p>Addresses at left identify editable uses. Read top to bottom within a sequence. A branch sends its result back to the next instruction. Click a test to collapse its children. Empty branches retain their input. Tests against zero are unresolved lexical values and cannot match a live word.</p>'
    block+='<h2 id="learn">1 · Learning from identity</h2><p>EVOLVE · seed 13340000 · first ordered program. These are the six accepted changes in order. Interval ends are exclusive. A zero-width interval inserts code. Each condition selects whether the new fragment replaces the old one on that row.</p>'
    block+=table(['Edit','Training hits','Interval','Apply when','Write'],log)
    block+='<h3>Final executable</h3>'+listing(e['after'],names,e['lex'])
    block+='<p><a href="04-evolve.json">All six recorded edits, witnesses and example responses</a></p>'
    block+='<h2 id="repair">2 · Revising an imported computation</h2><p>ADAPT · seed 15190000 · first changed-passive problem. Click either version to inspect the entire graph. The affected subexpression is highlighted at 6N.0, the first instruction on the false branch of test 6. This is the opaque target vocabulary.</p>'
    for k,h in [('start','Before · 11/24 training and 34/72 held'),('end','After · 24/24 training and 72/72 held')]:
        block+='<details class="version" open><summary>'+h+'</summary>'+listing(change[k],cols,mark='6N.0')+'</details>'
    block+='<p><a href="06-adapt.json">Original, revised, empty-start and return results</a></p>'
    block+='<h2 id="mixed">3 · One graph for two populations</h2><p>FUSE · seed 16250000 · first fitted mixed program. All values and channels are opaque. These scores are measurements of removing each imported sequence from its matching use in the final program. The components have different effects across families.</p>'
    block+=table(['Panel','Intact','Remove first','Remove second'],[[z['name'],z['full']['refs'],*[x['cut']['refs'] for x in z['cuts']]] for z in f['results']])
    block+=listing(f['attempt']['code'],cols)
    block+='<p><a href="07-import-1.txt">First bound import</a> · <a href="07-import-2.txt">Second bound import</a> · <a href="07-fuse.json">Program, bank and all predicted addresses</a></p>'
    style=Path('report/style.css').read_text()+'''
    main{margin:auto;padding:46px 24px 85px;max-width:950px}h1{font-size:44px}
    .step{display:grid;grid-template-columns:minmax(48px,auto) minmax(0,1fr);gap:10px;border-top:1px solid #d1e2df;padding:7px 5px;font-size:15px;line-height:1.55;overflow-wrap:anywhere}
    .ix{font:13px ui-monospace,Menlo,monospace;color:#395a5a;padding-top:3px}
    .stay{display:block;color:#54656a;font-style:italic;border:0;font-size:14px}
    summary{cursor:pointer;color:var(--accent);font-weight:620}
    .side{border-left:3px solid #258779;margin:.65em 0;padding-left:14px}
    .side.N{border-color:#a3562d}.side small{font-weight:bold;text-transform:uppercase;font-size:11px;letter-spacing:.08em}
    .changed{background:#fff0c8;border:1px solid #b88c45;border-radius:5px}
    .version{margin:1em 0;border:1px solid #d1e2df;padding:16px;border-radius:5px;background:white}
    .version>summary{font-size:18px;padding-bottom:8px}
    @media(max-width:600px){main{padding:23px 12px}.step{display:block;padding:5px;font-size:14px}.ix{font-size:11px}.side{padding-left:7px}.version{padding:8px}h1{font-size:32px}}
    '''
    Path('examples/graphs.html').write_text('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>QLM · Executable graph exhibits</title><style>'+style+'</style></head><body><main><a href="../REPORT.html">← Research report</a><h1>Inside three learned graphs</h1><a href="#learn">Learning</a> · <a href="#repair">Revision</a> · <a href="#mixed">Mixed program</a>'+block+'<footer><a href="../REPORT.html">Back to the report</a></footer></main></body></html>')
