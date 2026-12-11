#!/usr/bin/env bash
# Partial-refresh pilot E1. Usage: queue_refresh.sh <base_run> <tga_run> <out_name>
# Order is deliberate: endpoints -> SANITY GATE -> refresh modes -> final scoring (the last step).
source ~/Context-Optimizer/SAC/env.sh
cd ~/Context-Optimizer/SAC/sft || exit 1
B=../experiment/$1; T=../experiment/$2; O=../experiment/$3
RES=~/runs/$3_results.txt
run() { python ../util/refresh_eval.py --base_run $B --tga_run $T --out $O "$@" 2>&1 | grep -v "it/s\]"; }
echo "=== $3 start $(date -Is)"
run --mode k0; run --mode kall
python ../util/refresh_score.py sanity $O | tee $RES
if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "=== $3 STOPPED: sanity failed $(date -Is)" | tee -a $RES; exit 1; fi
for m in oracle1 overlap1 random1 overlap2; do run --mode $m; done
run --mode kall --lm_token base
python ../util/refresh_score.py report $O | tee -a $RES
echo "=== $3 DONE $(date -Is)" | tee -a $RES
