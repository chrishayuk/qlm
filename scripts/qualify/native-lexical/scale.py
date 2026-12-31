"""Measure the full native fit and audited edit. macOS, one new process per phase."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

binary, train, root, count = sys.argv[1:]
out = Path(root)
assert sys.platform == 'darwin' and not out.exists()
report = out.with_suffix('.jsonl')
with report.open('x') as log:
    for mode in ('fit', 'edit', 'verify-edit'):
        start = time.monotonic()
        command = [binary, mode, train, count, root, '1200']
        with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as child:
            try:
                while True:
                    pid, status, usage = os.wait4(child.pid, os.WNOHANG)
                    if pid:
                        child.returncode = os.waitstatus_to_exitcode(status)
                        break
                    if time.monotonic() - start > 1250:
                        raise TimeoutError(mode)
                    if shutil.disk_usage(out.parent).free < 40 * 2**30:
                        raise RuntimeError('low disk space')
                    stats = subprocess.check_output(['vm_stat'], text=True)
                    page = int(stats.split('page size of ')[1].split()[0])
                    reserve = sum(int(line.split()[2].strip('.')) * page
                                  for line in stats.splitlines()
                                  if line.startswith(('Pages free:', 'Pages inactive:')))
                    if reserve < 14 * 2**30:
                        raise RuntimeError('low memory reserve')
                    time.sleep(1)
            finally:
                if child.returncode is None:
                    child.kill()
                    child.wait()
            if child.returncode:
                raise RuntimeError((mode, child.returncode))
            row = json.loads(child.stdout.read())
            row.update(phase=mode, peak_bytes=usage.ru_maxrss,
                       db_bytes=sum(f.stat().st_size for f in out.rglob('*')
                                    if f.is_file() and f.name != 'pin'))
            print(json.dumps(row), file=log, flush=True)
            print(row, flush=True)
            if mode == 'edit':
                expected = row['withdrawal']
            if mode == 'verify-edit':
                assert row['verified'] == expected
