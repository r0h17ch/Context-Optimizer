#!/bin/bash
# usage: queue_sq.sh <tag> <base_run> <tga_run> <N> [<N> ...]
# Natural long documents (consecutive paragraphs of one SQuAD dev article). For each N:
# verify gate (cached path == original code; stop on fail) -> all modes -> score. Results: ~/runs/<tag>_results.txt
source ~/Context-Optimizer/SAC/env.sh; cd ~/Context-Optimizer/SAC/sft || exit 1
TAG=$1; B=../experiment/$2; T=../experiment/$3; shift 3
SQ=~/sac_assets/data/squad/dev-v1.1.json
RES=~/runs/${TAG}_results.txt
MODES=k0,kall,random2,bm25_1,bm25_2,bm25_4,oracle1,ret_bm25_1,ret_bm25_2,ret_bm25_4,hyb1+1,hyb2+1,hyb2+2
for N in "$@"; do
  O=../experiment/${TAG}_n$N
  python ../util/longdoc_eval.py --base_run $B --tga_run $T --n_chunks $N --out $O --squad_articles $SQ --verify 12 2>&1 | grep -v "it/s\]" | tee -a $RES
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "=== $TAG N=$N STOPPED: verify failed" | tee -a $RES; exit 1; fi
  python ../util/longdoc_eval.py --base_run $B --tga_run $T --n_chunks $N --out $O --squad_articles $SQ --modes $MODES 2>&1 | grep -v "it/s\]" | tail -3
  python ../util/longdoc_score.py $O | tee -a $RES
done
echo "=== $TAG DONE $(date -Is)" | tee -a $RES
