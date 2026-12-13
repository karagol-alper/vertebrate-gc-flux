#!/bin/bash
# Main run as it produced the results: per-family JTT+F+G4 fits on the fixed species tree,
# then polarised counts with the R0, R1 and R2 nulls (two workers).
# run_main.sh is the first launch, which fitted JTT+F+R4 and was stopped part-way; its finished
# fits were kept in .cache/fit_R4 and supply the alternative-model check (cfg_S4_R4.json).
set -e
C=$CS_WORKDIR/.cache; cd $CS_WORKDIR/results/code
python3 - <<EOF
import json
cfg = json.load(open("$C/cfg_main.json")); cfg["families"] = json.load(open("$C/final_list.json")); cfg["model"] = "JTT+F+G4"
json.dump(cfg, open("$C/cfg_main.json", "w")); print("config:", len(cfg["families"]), "families,", cfg["model"], "R", cfg["R"], "R2", cfg["R2"])
EOF
python3 -u fit_driver.py fit JTT+F+G4 $C/fit $C/final_list.json $C/species_tree.nwk 2 | tail -3
mkdir -p $C/counts
python3 -u count_worker.py $C/cfg_main.json 0 2 > $C/count_log0.txt 2>&1 &
python3 -u count_worker.py $C/cfg_main.json 1 2 > $C/count_log1.txt 2>&1 &
wait
echo "MAIN RUN DONE"
