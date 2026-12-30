from tab import *
r,d=setup()
out=defaultdict(Counter);memory=defaultdict(Counter);pairs=defaultdict(list)
def add(z,f,u,s):
 z['tasks']+=1;z['n']+=s['tests'];z['exact']+=u['same'];z['calls']+=u['calls'];z['ops']+=u['actions']
 z['fit']+=bool(f['solution']);z['halt_'+f['halt']]+=1
 z.update({k:f[k] for k in ('us','prep_us','plan','dependencies','trials','checks','states','signature_bytes')})
 z['spelling']+=len(f['first']);z['primitive']+=len(u['code'])
 z['solutions']+=f['log'][-1]['matches'] if f['log'] else 0
 if u['score']:
    z['refs']+=u['score']['refs'];z['run_us']+=u['score']['us']
    z['nodes']+=u['score']['nodes'];z['train']+=u['learn']['hits'];z['train_n']+=u['learn']['n']
    z['perfect']+=u['score']['n']==u['score']['refs']
for m,t in stream(r,'academy'):
 s=m['s'];tmp=defaultdict(Counter)
 for a in t['retention']:
    b='shadow' if a['shadow'] else 'real';z=memory[b,a['stage']]
    add(z,m[b]['past'][a['stage']][a['i']],a['audit'],s)
 for x,u in zip(m['exams'],t['results'],strict=True):
    key=x['kind'],x['stage'],x['examples'],x['pool']
    add(out[key],x['fit'],u,s);add(tmp[key],x['fit'],u,s)
 for (*key,arm),z in tmp.items():
    if arm=='history':continue
    main=tmp[*key,'history']
    delta(pairs,(*key,arm),'accuracy',(main['refs']-z['refs'])/z['n'])
    delta(pairs,(*key,arm),'search_us_per_task',(main['us']-z['us'])/z['tasks'])
cols=['kind','stage','examples','pool']
summarize(d,'scores',cols,out);summarize(d,'retention',['bank','stage'],memory)
paired(d,'paired',cols+['metric'],pairs)
