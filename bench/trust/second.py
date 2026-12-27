"""Fresh validation cohort and ordinal integrity checks."""
import sys,pyarrow.parquet as pq,re
from pathlib import Path
raw,base,new=map(Path,sys.argv[1:])
p=next(raw.glob('validation-*.parquet'))
stories=next(pq.ParquetFile(p).iter_batches(1000,columns=['text'],use_threads=False)).column(0).to_pylist()
docs=[(i,re.findall(r"[^\W\d_]+(?:['’\-][^\W\d_]+)*",s)) for i,s in enumerate(stories)]
cohort=[(i,' '.join(w[:64]))for i,w in docs if len(w)>=64]
assert [v for _,v in cohort[32:288]]==(base/'data/test.txt').read_text().splitlines()
chosen=cohort[288:544]
assert len(chosen)==256 and not set(x for _,x in chosen)&set(x for _,x in cohort[:288])
(new/'data/test.txt').write_text(''.join(x+'\n' for _,x in chosen))
(new/'data/test.ids').write_text(''.join(str(i)+'\n' for i,_ in chosen))
