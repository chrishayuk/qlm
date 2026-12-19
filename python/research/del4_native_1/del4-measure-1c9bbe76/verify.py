"""Validate the saved development comparisons without loading a model."""
from pathlib import Path
import json, statistics

def load(file):
    return json.loads(Path(file).read_text())

timings = load('timings.json')
assert len(timings) == 6
base = None
for i, name in enumerate(('original','current')):
    times = [t for t in timings if t['system'] == name]
    assert len(times) == 3
    for trial in times:
        header,*rows = map(json.loads,Path(f"{name}-{trial['trial']}.jsonl").read_text().splitlines())
        assert header['checkpoint_id'] == trial['checkpoint']
        assert header['engine_revision'] == trial['engine']
        assert len(rows)==9 and all('error' not in a and len(a['ids'])==200 for a in rows)
        seq = [(r['text'],r['ids']) for r in rows]
        if base is None:
            base = seq
        assert seq == base
    print(name, 'tokens/s',statistics.median(1800/t['elapsed'] for t in times),
          'peak MiB',max(t['rss'] for t in times)/2**20)
    for task,n in [('owners',48),('total',24)]:
        h,out = load(f'{task}-{i}.json')
        assert h['engine_revision']==header['engine_revision'] and h['checkpoint_id']==header['checkpoint_id']
        assert len(out)==n and len(set(r['prompt'] for r in out))==n
        assert all(r['ok']==(r['text'].splitlines()[0].strip()==r['gold']) for r in out)
        if i:
            assert out == load(f'{task}-0.json')[1]
        print(task,sum(r['ok'] for r in out),n)
        if task=='owners':
            print('products',sum(str(int(r['prompt'].split()[3])*int(r['prompt'].split()[7]))==r['text'].strip() for r in out))
