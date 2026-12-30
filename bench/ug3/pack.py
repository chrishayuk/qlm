"""Package a completed study into a fresh location. Refuse to overwrite existing records."""
import argparse,os,pathlib,tarfile,shutil,hashlib,sys
from pathlib import Path
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def omit(d,names):
    exclude={'.DS_Store','__pycache__','.git'}
    if Path(d).resolve()==Path.cwd():exclude.add('target')
    return exclude.intersection(names)
def pack(dest):
    dest=Path(dest).resolve()
    if dest.is_relative_to(Path.cwd()):raise ValueError('Choose a destination outside this bundle')
    z=dest.with_name(dest.name+'.tar.gz')
    if dest.exists() or z.exists():raise FileExistsError(dest)
    shutil.copytree('.',dest,ignore=omit)
    files=sorted(p.relative_to(dest) for p in dest.rglob('*') if p.is_file() and p!=dest/'SHA256SUMS')
    with (dest/'SHA256SUMS').open('w') as f:
        for p in files:print(sha(dest/p),'',p.as_posix(),file=f)
    def clean(info):
        info.uid=info.gid=0; info.uname=info.gname=''
        return info
    with tarfile.open(z,'x:gz',compresslevel=5,format=tarfile.PAX_FORMAT) as t:t.add(dest,arcname=dest.name,filter=clean)
    with tarfile.open(z,'r:gz') as t:
        items=[p for p in t if p.isfile()]
        assert len(items)==len(files)+1
        assert all(Path(p.name).parts[0]==dest.name and '..' not in Path(p.name).parts for p in items)
        assert not any(p.issym() or p.islnk() for p in t.getmembers())
    print(len(files),'files plus manifest,',sum((dest/p).stat().st_size for p in files),'bytes before compression')
    print(z,z.stat().st_size,'bytes')
    print('manifest',sha(dest/'SHA256SUMS'))
    print('archive',sha(z))
if __name__=='__main__':pack(sys.argv[1])
