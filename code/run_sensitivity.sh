#!/bin/bash
C=$CS_WORKDIR/.cache; cd $CS_WORKDIR/results/code
while pgrep -f 'count_worker.py' > /dev/null; do sleep 15; done
echo start S1_r2split $(date -u +%H:%M:%S)
python3 -u count_worker_v2.py $C/cfg_S1_r2split.json 0 2 > $C/log_S1_r2split_0.txt 2>&1 &
python3 -u count_worker_v2.py $C/cfg_S1_r2split.json 1 2 > $C/log_S1_r2split_1.txt 2>&1 &
wait
echo start S2_r2broad $(date -u +%H:%M:%S)
python3 -u count_worker_v2.py $C/cfg_S2_r2broad.json 0 2 > $C/log_S2_r2broad_0.txt 2>&1 &
python3 -u count_worker_v2.py $C/cfg_S2_r2broad.json 1 2 > $C/log_S2_r2broad_1.txt 2>&1 &
wait
echo start S3_midpoint $(date -u +%H:%M:%S)
python3 -u count_worker_v2.py $C/cfg_S3_midpoint.json 0 2 > $C/log_S3_midpoint_0.txt 2>&1 &
python3 -u count_worker_v2.py $C/cfg_S3_midpoint.json 1 2 > $C/log_S3_midpoint_1.txt 2>&1 &
wait
echo start S4_R4 $(date -u +%H:%M:%S)
python3 -u count_worker_v2.py $C/cfg_S4_R4.json 0 2 > $C/log_S4_R4_0.txt 2>&1 &
python3 -u count_worker_v2.py $C/cfg_S4_R4.json 1 2 > $C/log_S4_R4_1.txt 2>&1 &
wait
echo SENSITIVITY DONE $(date -u +%H:%M:%S)
