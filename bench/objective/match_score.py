"""Score only frozen checkpoints. All predictions by qlm run."""
import gzip,json,subprocess,sys,collections
from pathlib import Path
base,out=map(Path,sys.argv[1:3])
stats=collections.defaultdict(collections.Counter)
for d in sorted(out.iterdir()):
    held=json.loads((base/'v01'/d.name/'held.json').read_text())
    ex=sum(held.values(),[])
    inp=''.join(json.dumps(dict(prompt=e['prompt'],max_tokens=0,distribution=True))+'\n' for e in ex)
    for f in sorted(d.glob('*.json')):
        if not json.loads(f.read_text())['checkpoint']:continue
        def run():
            return subprocess.run([Path(sys.argv[3]) if len(sys.argv)>3 else base/'qlm','run',f.with_suffix('')],input=inp.encode(),capture_output=True,check=True,timeout=90).stdout
        raw=run()
        assert raw==run()
        f.with_suffix('.jsonl.gz').write_bytes(gzip.compress(raw,mtime=0))
        counts=stats[f.stem]
        for line,e in zip(raw.splitlines()[1:],ex,strict=True):
            z=json.loads(line)['distribution']
            assert z['replay_equal']
            best=max(range(len(z['log_probs'])),key=z['log_probs'].__getitem__)
            counts['n']+=1
            counts['hit']+=int(z['vocab'][best]==e['answer'])
            counts['reads']+=int(z['evidence']['decisions'][0]['terms']['reads']==[len(e['prompt'].split())-2])
print(json.dumps(stats,sort_keys=True))
