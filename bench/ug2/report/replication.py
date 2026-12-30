"""Check clean-process log coverage against frozen group lengths."""
import ast,json,pathlib
from pathlib import Path
from collections import Counter
seen=Counter()
for line in Path('runs/final-repro.log').read_text().splitlines():
    assert line.endswith(' seconds OK')
    key=ast.literal_eval(line.split(') [')[0]+')')
    seen[key]+=1
expected=Counter()
for group in ['joint/joint','twins/silent','twins/twins','grow/edits']:
    count=0
    for j,s in enumerate(open('runs/'+group+'.spec'),1):
        for name in ['fit or assessment','test from fresh fit']:expected[(group,j,name)]+=1
        count+=1
    print(group,count)
assert expected==seen
assert len(expected)==448
print('All 224 fit and evaluation pairs checked')
for f in Path('src').rglob('*.rs'):
    assert f.read_bytes()==(Path('runs/joint')/f).read_bytes()
print('Top-level Rust files match final frozen source')
