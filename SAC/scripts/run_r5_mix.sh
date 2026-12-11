#!/usr/bin/env bash
source ~/Context-Optimizer/SAC/env.sh
cd ~/Context-Optimizer/SAC || exit 1
bash scripts/run_pilot.sh r5_mix
echo "R5_MIX_DONE $(date -Is)"
