#!/bin/bash
# M2: train r6_coex (coexistence training next to frozen r0_sac) -> composite LongDoc -> natural SQuAD-article docs
cd ~/Context-Optimizer/SAC && bash scripts/run_pilot.sh r6_coex >> ~/runs/r6_coex.log 2>&1
echo "R6_DONE $(date -Is)" >> ~/runs/r6_coex.log
[ -f experiment/r6_coex/output/instruction_adapter.pt ] || { echo "=== CHAIN_R6 STOPPED: no adapter"; exit 1; }
cd experiment; for n in 8 16 4; do mkdir -p ld_coex_n$n; cp ld_o1_n$n/docs.json ld_coex_n$n/; done
bash ~/runs/queue_sq.sh sq_coex r0_sac r6_coex 8 16 4
bash ~/runs/queue_longdoc.sh r0_sac r6_coex ld_coex 8 16 4
bash ~/runs/queue_longdoc_extra.sh r0_sac r6_coex ld_coex ret_bm25_1,ret_bm25_2,ret_bm25_4,hyb1+1,hyb2+1,hyb2+2 8 16 4
echo "=== CHAIN_R6 DONE $(date -Is)"
