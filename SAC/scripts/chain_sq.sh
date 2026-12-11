#!/bin/bash
# M1: natural SQuAD-article docs for the order-1 pair, order-2 pair and the dropout adapter; then hybrid modes on composite o2
bash ~/runs/queue_sq.sh sq_o1 r0_sac r3_tga 8 16 4
bash ~/runs/queue_sq.sh sq_o2 r0_sac_s2 r3_tga_s2 8 16 4
bash ~/runs/queue_sq.sh sq_mix r5_mix r5_mix 8 16 4
bash ~/runs/queue_longdoc_extra.sh r0_sac_s2 r3_tga_s2 ld_o2 hyb1+1,hyb2+1,hyb2+2 8 16 4
echo "=== CHAIN_SQ DONE $(date -Is)"
