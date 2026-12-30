from measured import *
for q in (32,0,8):
    g=str(q); f=root/(g+'.spec')
    with f.open('x') as fd:
        for i in range(4):
            print(json.dumps(dict(seed=8130+i,n=32,h=4,breaks=q,test=32,length=10,limit=1024,bound=64,modes=['plain','reverse','narrow'])),file=fd)
    run(g,f,root/(g+'.model'),['flat'])
    run(g,root/(g+'.model'),root/(g+'.eval'),['listen'])
