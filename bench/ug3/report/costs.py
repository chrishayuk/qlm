from pathlib import Path
import csv,collections
def generate():
    summary=collections.defaultdict(dict)
    for row in csv.DictReader(open('receipts/costs.csv')):
        if row['kind']=='final':summary[row['study']][row['stage']]=row
    order='locate meta scale bind weave reify grow splice transfer lang hinge iterate evolve remap adapt fuse stress budget dose prose read'.split()
    assert sorted(summary)==sorted(order)
    heads={'scale':'JOINT-002','grow':'GROW-002','transfer':'TRANSFER-002','lang':'LANG-002','locate':'LOCATE + EDIT'}
    lines=['| Study and protocol | Input rows | Fit s | Test s | Peak MiB | Fit KiB |','|---|---:|---:|---:|---:|---:|']
    for name in order:
        m=summary[name]['model'];e=summary[name]['eval']
        lines.append('| [{}]({}.md) | [{}](runs/{}/{}.spec) | {:.2f} | {:.2f} | {:.1f} | {:,} |'.format(heads.get(name,name.upper()),name.upper(),m['spec_rows'],name,m['group'],float(m['elapsed_s']),float(e['elapsed_s']),max(float(m['peak_MiB']),float(e['peak_MiB'])),round(int(m['bytes'])/1024)))
    return '\n'.join(lines)
