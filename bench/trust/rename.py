"""Diagnostic domain relabelling. Generate a symbol for each surface on first occurrence."""
from pathlib import Path
import sys
root=Path(sys.argv[1])
d={}
for split,out in [('other_memory','other_disjoint'),('other_test','other_disjoint_test')]:
    with (root/(out+'.txt')).open('x') as dst:
        for line in (root/(split+'.txt')).read_text().splitlines():
            print(' '.join(d.setdefault(w,'~'+str(len(d))) for w in line.split()),file=dst)
for f in ('cal','screen','pool'):
    assert not any('~' in w for w in (root/(f+'.txt')).read_text().splitlines())
print(len(d),'distinct target-only labels')
