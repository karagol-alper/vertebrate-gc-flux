#!/bin/bash
# Main run: top-up alignment to cover cleanup losses, cleanup, per-family fits, counting with nulls.
set -e
C=$CS_WORKDIR/.cache; cd $CS_WORKDIR/results/code
python3 -u align_driver.py 1260 > $C/align_log2.txt 2>&1
python3 -u clean_families.py 1200
python3 -c "import json; f=json.load(open('$C/final_families.json'))['families']; json.dump(f, open('$C/final_list.json','w')); print(len(f), 'families')"
python3 -u fit_driver.py fit JTT+F+R4 $C/fit $C/final_list.json $C/species_tree.nwk 2
python3 - <<EOF
import json
cfg = json.load(open("$C/cfg_main.json")); cfg["families"] = json.load(open("$C/final_list.json"))
json.dump(cfg, open("$C/cfg_main.json", "w")); print("config:", len(cfg["families"]), "families, R", cfg["R"], "R2", cfg["R2"])
EOF
mkdir -p $C/counts
python3 -u count_worker.py $C/cfg_main.json 0 2 > $C/count_log0.txt 2>&1 &
python3 -u count_worker.py $C/cfg_main.json 1 2 > $C/count_log1.txt 2>&1 &
wait
echo "MAIN RUN DONE"
