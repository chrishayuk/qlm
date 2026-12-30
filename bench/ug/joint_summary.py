import sys,json,collections,statistics as st,pathlib as pl
for root in sys.argv[1:]:
    for f in sorted(pl.Path(root).glob('*.model')):
        models=list(map(json.loads,open(f)))
        print(f.stem,len(models))
        print('programs median, min, max; cut',st.median(len(x['models']) for x in models),min(len(x['models']) for x in models),max(len(x['models']) for x in models),sum(x['summary']['search_cut'] or x['summary']['expansion_cut'] for x in models))
        if not f.with_suffix('.eval').exists():continue
        data=[x for x in map(json.loads,open(f.with_suffix('.eval'))) if x['part']=='contrast' and x['budget'] in [0,3,8]]
        for mode in ['active','random','collapse','sham']:
            for b in [0,3,8]:
                group=[x for x in data if x['mode']==mode and x['budget']==b]
                if group: print(mode,b,round(st.mean(x['alive'] for x in group),2),*[round(st.mean(x['grade'][k]/x['grade']['n'] for x in group),3) for k in ['right','history','agreed','agreed_right','any','split']])
