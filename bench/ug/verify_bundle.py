"""Verify delivered files. Extra local build outputs are ignored."""
import hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
manifest=root/'SHA256SUMS'
seen=set()
size=0
for entry in manifest.read_text().splitlines():
    expected,relative=entry.split('  ',1)
    target=root/relative
    if not target.resolve().is_relative_to(root) or relative in seen:
        raise ValueError(relative)
    seen.add(relative)
    with target.open('rb') as fp:
        actual=hashlib.file_digest(fp,'sha256').hexdigest()
    if expected!=actual:raise ValueError('Changed file '+relative)
    size+=target.stat().st_size
if not seen:raise ValueError('Empty manifest')
print(f'Verified {len(seen):,} files and {size:,} bytes against SHA256SUMS')
