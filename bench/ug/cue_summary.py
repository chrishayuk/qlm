import json,collections,sys
for file in sys.argv[1:]:
 rows=[json.loads(l) for l in open(file)]
 print(file)
 for mode in dict.fromkeys(x['mode'] for x in rows):
    vals=[x for x in rows if x['mode']==mode]
    mx=max(x['count'] for x in vals)
    print(mode,'novel hits by n',[(n,sum(x['score']['hit'] for x in vals if x['count']==n and x['part']=='novel')) for n in sorted(set(x['count'] for x in vals))])
    print('full',[ (part,*[sum(x['score'][m] for x in vals if x['count']==mx and x['part']==part) for m in ['n','hit','refs','actions']]) for part in ['known','long','flip','unknown']])
