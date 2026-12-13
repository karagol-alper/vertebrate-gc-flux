#!/bin/bash
# Resume after the machine restart: finish the midpoint-rooting (S3) and alternative-model (S4)
# runs, then keep fitting codon models; in parallel, count codons for every fitted family.
# Codon work stops at a deadline (seconds from now, first argument).
C=$CS_WORKDIR/.cache; cd $CS_WORKDIR/results/code
DEADLINE=$(( $(date +%s) + ${1:-4500} ))
echo "resume start $(date -u +%T), deadline $(date -u -d @$DEADLINE +%T)" > $C/resume_log.txt
(
  python3 -u count_worker_v2.py $C/cfg_S3_midpoint.json 0 1 > $C/log_S3_midpoint_r.txt 2>&1
  python3 -u count_worker_v2.py $C/cfg_S4_R4.json 0 1 > $C/log_S4_R4_r.txt 2>&1
  echo "sensitivity done $(date -u +%T)" >> $C/resume_log.txt
  timeout $(( DEADLINE - $(date +%s) )) python3 -u codon_fit.py 0 1 >> $C/cds/fit_log.txt 2>&1
  echo "fits stopped $(date -u +%T)" >> $C/resume_log.txt
  touch $C/cds/fits_stopped
) &
(
  rm -f $C/cds/fits_stopped
  while true; do
    timeout $(( DEADLINE - $(date +%s) )) python3 -u codon_count.py 0 1 >> $C/cds/count_log_r.txt 2>&1
    [ $(date +%s) -ge $DEADLINE ] && break
    if [ -f $C/cds/fits_stopped ]; then
      timeout $(( DEADLINE - $(date +%s) )) python3 -u codon_count.py 0 1 >> $C/cds/count_log_r.txt 2>&1
      break
    fi
    sleep 30
  done
  echo "codon counts stopped $(date -u +%T)" >> $C/resume_log.txt
) &
wait
echo "RESUME DONE $(date -u +%T)" >> $C/resume_log.txt
