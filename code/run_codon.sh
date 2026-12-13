#!/bin/bash
C=$CS_WORKDIR/.cache; cd $CS_WORKDIR/results/code
while true; do
  python3 -u codon_fit.py 0 1 >> $C/cds/fit_log.txt 2>&1
  nprep=$(ls $C/cds/aln/*.json 2>/dev/null | wc -l); nfit=$(ls $C/cds/fit/*.done.json 2>/dev/null | wc -l)
  if [ "$nprep" -ge 150 ] && [ "$nfit" -ge "$nprep" ]; then break; fi
  sleep 20
done
echo FITS DONE $(date -u +%H:%M:%S)
python3 -u codon_count.py 0 2 > $C/cds/count_log0.txt 2>&1 &
python3 -u codon_count.py 1 2 > $C/cds/count_log1.txt 2>&1 &
wait
echo CODON COUNTS DONE $(date -u +%H:%M:%S)
