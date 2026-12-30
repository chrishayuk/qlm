"""Pivot selected aggregate CSV metrics. Use g=prefix or full, p=part, m=mode and b=budget."""
import sys,csv,collections as co,statistics as st
def show(k,fields,**preds):
    tbl=co.defaultdict(dict)
    with open('tables/'+k+'.csv') as f:
        for row in csv.DictReader(f):
            if any(row[dict(g='group',m='mode',p='part',b='budget')[p]] not in v.split(',') for p,v in preds.items()):continue
            if not row['metric'] in [a.lstrip('~') for a in fields]:continue
            key=tuple(row[f] for f in ('group','part','mode','budget','seeds'))
            tbl[key][row['metric']]=float(row['mean']);tbl[key]['~'+row['metric']]=float(row['median'])
    print(' '.join(fields))
    for key,v in tbl.items():print(' '.join(key),*(round(v[x],2) if x in v else '-' for x in fields))
if __name__=='__main__':show(sys.argv[1],sys.argv[2].split(),**dict(s.split('=') for s in sys.argv[3:]))
