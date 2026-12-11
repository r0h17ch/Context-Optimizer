#!/bin/bash
# usage: queue_longdoc_extra.sh <base_run> <tga_run> <tag> <modes> <N> [<N> ...]   (adds modes to existing longdoc dirs)
source ~/Context-Optimizer/SAC/env.sh; cd ~/Context-Optimizer/SAC/sft || exit 1
B=../experiment/$1; T=../experiment/$2; TAG=$3; MODES=$4; shift 4
RES=~/runs/${TAG}_extra_results.txt
for N in "$@"; do
  O=../experiment/${TAG}_n$N
  [ -f $O/docs.json ] || { echo "missing $O/docs.json" | tee -a $RES; exit 1; }
  python ../util/longdoc_eval.py --base_run $B --tga_run $T --n_chunks $N --out $O --modes $MODES 2>&1 | grep -v "it/s\]" | tail -2
  python ../util/longdoc_score.py $O | tee -a $RES
done
echo "=== $TAG extra DONE $(date -Is)" | tee -a $RES
