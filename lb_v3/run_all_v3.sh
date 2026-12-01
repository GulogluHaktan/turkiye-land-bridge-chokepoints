#!/bin/sh
cd "$(dirname "$0")"
P=${PYTHON:-python}
$P ecr_headroom.py > ecr_headroom.log 2>&1
$P ecr_headroom2.py > ecr_headroom2.log 2>&1
$P ecr_smpc_run.py > ecr_smpc.log 2>&1 &
$P ecr_rl2.py > ecr_rl2.log 2>&1 &
$P ecr_rl3.py > ecr_rl3.log 2>&1 &
wait
$P ecr_rl_scratch.py > ecr_scratch.log 2>&1
echo ALL_V3_DONE > all_v3_done.txt
