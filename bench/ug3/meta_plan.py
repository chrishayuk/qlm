from pathlib import Path
import sys,json
p=Path(sys.argv[1]);dev=sys.argv[2]=='dev'
json.dump(dict(spec=['mfit'],model=['mtest']),open(p/'commands.json','x'))
with (p/'patterns.spec').open('x') as f:
 for j in range(3 if dev else 32):
    print(json.dumps(dict(seed=(23120 if dev else 2250000)+j,k=5,train_depth=3,test_depth=5,history=40 if dev else 96,targets=5 if dev else 16,caps=[1,4,16,64],n=32,tests=32,bound=500000)),file=f)
