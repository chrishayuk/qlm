"""Retrospective, same native control path, same cases and ceilings."""
from pathlib import Path
import json,subprocess,sys,time
caller,src,out=map(lambda p:Path(p).resolve(),sys.argv[1:])
out.mkdir()
for bank in sorted(src.iterdir()):
    d=out/bank.name;d.mkdir()
    for pool,modes in [(False,['plain','order','align']), (True,['plain','align','align-history','look-align'])]:
        for mode in modes:
            name=('both-' if pool else 'single-')+mode
            args=[caller,bank/'shell',bank/'probe',bank/'cold.json',d/name,'32','4','4','5200000','104000000']
            if mode!='plain':
                history='-' if mode=='align' else str(bank/'prior')
                args+=['--schedule='+mode.replace('-history','')+',71,'+history]
            if pool:args.append(bank/'other')
            args.append(bank/'prior')
            start=time.perf_counter()
            with (d/(name+'.json')).open('wb') as a,(d/(name+'.log')).open('wb') as b:
                subprocess.run(args,stdout=a,stderr=b,check=True,timeout=140)
            raw=json.loads((d/(name+'.json')).read_text())
            print(bank.name,name,int(bool(raw['checkpoint'])),raw['fit']['expansions'],raw['fit']['work'],raw['us'],round(time.perf_counter()-start,5),flush=True)
