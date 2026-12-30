"""Rebuild every published table in an expendable copy and check exact CSV content."""
from pathlib import Path
import subprocess as sp
import hashlib,sys
def table_hashes():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('tables').glob('*.csv')}
names=['confirm','command','ask','stream','joint','flat','quest']
before=table_hashes()
for file in ['metrics','paired','fixed_work','quest_all','costs','coverage_audit','composition_summary',
             'context_audit','equality_audit','clock_check','frontier_audit','fold_audit','revisit_audit','claims']:
    sp.run([sys.executable,file+'.py',*(names if file in ('metrics','paired') else [])],check=True,timeout=900)
after=table_hashes()
assert before==after,[n for n in set(before)|set(after) if before.get(n)!=after.get(n)]
print('Every table matched its serialized contents.',len(before),'CSV files.')
