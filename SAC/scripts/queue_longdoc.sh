#!/bin/bash
# usage: queue_longdoc.sh <base_run> <tga_run> <tag> <N> [<N> ...]
# For each N: verify cached path == original code (gate) -> run all modes -> score. Results: ~/runs/<tag>_results.txt
source ~/Context-Optimizer/SAC/env.sh; cd ~/Context-Optimizer/SAC/sft || exit 1
B=../experiment/$1; T=../experiment/$2; TAG=$3; shift 3
RES=~/runs/${TAG}_results.txt
MODES=k0,kall,random1,random2,random4,bm25_1,bm25_2,bm25_4,oracle1
for N in "$@"; do
  O=../experiment/${TAG}_n$N
  python ../util/longdoc_eval.py --base_run $B --tga_run $T --n_chunks $N --out $O --verify 12 2>&1 | grep -v "it/s\]" | tee -a $RES
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "=== $TAG N=$N STOPPED: verify failed" | tee -a $RES; exit 1; fi
  python ../util/longdoc_eval.py --base_run $B --tga_run $T --n_chunks $N --out $O --modes $MODES 2>&1 | grep -v "it/s\]" | tail -3
  python ../util/longdoc_score.py $O | tee -a $RES
done
echo "=== $TAG DONE $(date -Is)" | tee -a $RES
