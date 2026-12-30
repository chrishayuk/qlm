#!/bin/zsh
set -eu
cd "${0:A:h}"
for i in 0 1 2 3;do
    for stage in audit replay;do
        out=runs/coverage/edit-$i.$stage
        if [[ -e $out ]];then
            test -f $out.receipt
            continue
        fi
        perl -e 'alarm 500;exec @ARGV' python3 - runs/coverage "$stage" "$i" <<'PY'
from measured import *
name='edit-'+sys.argv[3]
run(name,root.parent/'quest'/(name+'.model'),root/(name+'.'+stage),['coverage'])
PY
    done
done
python3 coverage_audit.py
