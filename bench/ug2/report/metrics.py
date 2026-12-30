from pathlib import Path
from collections import defaultdict
import csv,json
read=list(csv.DictReader(open('tables/verified.csv')))
arm=defaultdict(list)
for row in read:
    arm[row['study']].append(row)
hdr=['Study','Input rows','Fit or audit, s','Test, s','Peak MiB','All passes, s']
rows=[]
for name,values in arm.items():
    def t(stage):return sum(float(v['elapsed_s']) for v in values if v['stage']==stage)
    n=sum(int(v['spec_rows']) for v in values if v['stage']=='model')
    rows.append([name,n,round(t('model'),2),round(t('eval'),2) or '—',round(max(float(v['peak_MiB']) for v in values),1),round(sum(float(v['elapsed_s']) for v in values),2)])
out=['| '+' | '.join(hdr)+' |','|---|---:|---:|---:|---:|---:|']
for row in rows:out.append('| '+' | '.join(map(str,row))+' |')
Path('report/costs.inc').write_text('\n'.join(out)+'\n')
print(len(arm),len(set((x['study'],x['group']) for x in read)),len(read))
for stage in ['model','eval','replay','retrain']:
    print(stage,sum(int(z['spec_rows']) for z in read if z['stage']==stage))
print(max((float(x['peak_MiB']),x['study']) for x in read))
print(sum(float(x['elapsed_s']) for x in read),sum(float(x['user_s']) for x in read))
