import sys,json,collections
for path in sys.argv[1:]:
 d=collections.defaultdict(list)
 for l in open(path):
    x=json.loads(l);d[x['mode']].append(x)
 for mode,g in d.items():
    print(mode,len(g),[sum(x['scores'][k]['refs'] for x in g) for k in range(3)],sum(x['scores'][0]['n'] for x in g))
 print(collections.Counter(x['fit']['guarded'] for x in d['alias']))
 print({k:sum(x['audit'][k] for x in d['alias']) for k in 'intact redirected removed_to_query sham restored calls'.split()})
