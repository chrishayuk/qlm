import pathlib,sys,json
out=pathlib.Path(sys.argv[1]);pilot=sys.argv[2]=='dev'
a='pride_and_prejudice';b='frankenstein';c='moby_dick'
def cut(book,offset,n):return dict(book=book,offset=offset,n=n)
json.dump(dict(spec=['ctrain'],model=['ctest']),open(out/'commands.json','x'))
plan=dict(calibration=cut(b,2000,512) if pilot else cut(c,151000,2048),train=cut(b,4096,4096) if pilot else cut(c,155000,49152),
          tests=[cut(b,44000,2048)] if pilot else [cut(c,78000,32768),cut(b,24000,16384),cut(a,119000,4096)],
          span=24,batch=256,seed=9950 if pilot else 821000,seeds=4 if pilot else 48,groups=[64,16,4],
          policies=['uniform','maximum','minimum','adaptive','mixture','corrected'],committee=16,refresh=16)
with open(out/'pool.spec','x') as f:print(json.dumps(plan),file=f)
