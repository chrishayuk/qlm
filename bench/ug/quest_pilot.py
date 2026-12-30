from measured import *
f=root/'dev.spec'
with f.open('x') as fd:
    for i in range(6):
        print(json.dumps(dict(spec=dict(seed=8250+i,n=32,h=4,breaks=0,test=48,length=10,limit=4096,bound=64,modes=['plain']),cap=32,labels=12)),file=fd)
run('dev',f,root/'dev.model',['quest'])
run('dev',root/'dev.model',root/'dev.eval',['challenge'])
