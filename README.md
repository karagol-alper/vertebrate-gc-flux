# vertebrate-gc-flux
# Local GC landscapes set the direction of amino-acid change across vertebrate proteomes

Code, inputs and results for Karagöl & Karagöl, *Local GC landscapes set the direction of amino-acid change across vertebrate proteomes* (manuscript submitted).

The analysis counts expected amino-acid substitutions on every branch of 1,200 one-to-one orthologue families from 40 vertebrate genomes (Ensembl release 116). It splits the net substitution flux exactly into a compositional (gradient) part and a cyclic part, and compares each statistic with parametric-bootstrap nulls that pass simulated alignments through the same reconstruction.

## Contents

| Folder | What it holds |
|---|---|
| `code/` | Python modules and launch scripts used for the analysis (see [Code](#code)) |
| `configs/` | Counting configurations for the main run and the four sensitivity runs; `setup_workdir.sh` fills in local paths |
| `data/` | Compressed inputs and intermediates: Ensembl 116 BioMart tables, coding sequences and UniProt transmembrane annotations (`inputs_ensembl116.tar.gz`), protein alignments (`alignments.tar.gz`), species tree and per-family IQ-TREE fits (`trees_and_fits.tar.gz`), codon alignments and codon-model fits (`codon_subset.tar.gz`) |
| `notebook/analysis_record.ipynb` | Every analysis cell in the order it ran, with its recorded output: data retrieval, checks, final statistics, tables and figures |
| `results/` | Figures, tables, Supplementary Data and the other result tables |

## Requirements

- Python 3.13 with NumPy 2.5.3, SciPy 1.18.1, pandas 3.0.5 and Matplotlib 3.11.2
- IQ-TREE 2.3.6, MAFFT 7.526 and PREQUAL 1.02
- PAML 4.10.10, used only for its JTT exchangeability file `dat/jones.dat`

`environment.yml` creates this environment with conda (conda-forge and bioconda); `requirements.txt` lists the Python packages alone.

## Setting up

```bash
conda env create -f environment.yml
conda activate vertebrate-gc-flux
bash setup_workdir.sh            # creates ./work, unpacks data/ and writes the configs with local paths
export CS_WORKDIR=$PWD/work
```

The scripts read and write under `$CS_WORKDIR/.cache` and expect the code at `$CS_WORKDIR/results/code`, which the setup script links to `code/`. They find PREQUAL, MAFFT and IQ-TREE on `PATH`, or in `$TOOLS_BIN` if it is set.

## How the results were produced

The steps below are listed in the order they ran. Data retrieval, family sampling and the final statistics, tables and figures ran as notebook cells; the long steps ran as scripts.

1. **Inputs** (notebook). One-to-one orthologues, peptides, gene GC content and coding sequences for 40 species from Ensembl 116 BioMart, and transmembrane segments from UniProt. Of 20,107 human protein-coding genes, 8,223 had one-to-one orthologues in at least 34 of the 40 species including the elephant shark; 1,600 of these were drawn in random order (seed 20261211). All retrieved tables are in `inputs_ensembl116.tar.gz`.
2. **Alignment.** `align_driver.py` (PREQUAL masking, MAFFT FFT-NS-i, column filtering), then `clean_families.py 1200` (sequences covering under half of the kept columns removed), giving 1,200 families.
3. **Species tree.** `species_tree.py 150`: IQ-TREE under LG+F+G4 on a 150-family supermatrix, constrained to the NCBI Taxonomy and rooted at the elephant shark.
4. **Model pilot.** `fit_driver.py test` on 50 families (`results/analysis/model_pilot.csv`).
5. **Main run.** `run_main_jttg4.sh`: per-family JTT+F+G4 fits on the fixed topology, then polarised counts with the R0, R1 and R2 nulls (`count_worker.py`). `run_main.sh` is the first launch, which fitted JTT+F+R4 and was stopped part-way; its finished fits were kept for the alternative-model check.
6. **Sensitivity runs.** `run_sensitivity.sh` (`count_worker_v2.py`): R2-split, the reference null, with per-branch counts (1,200 families); R2 with ten pseudocounts (600 families); midpoint rooting (300 families); JTT+F+R4 (78 families). After a machine restart, `run_resume.sh` finished the last two runs and continued the codon work.
7. **Codon subset.** `codon_prep.py`, `codon_fit.py` and `codon_count.py` (through `run_codon.sh` and `run_resume.sh`), then `codon_final.py`: 139 families with GY94+F3x4+G4 fits and a site-heterogeneous stationary codon null.
8. **Statistics, tables and figures** (notebook), using `analysis.py`, `projections.py`, `branches.py`, `final_analysis.py`, `results_tables.py` and `codon_analysis.py`.

The per-family count files of steps 5 to 7 (about 2.7 GB) are not included; the scripts regenerate them, which takes several hours on two CPU cores.

The notebook is a record, not a script. Its cells ran in one long-lived Python session; some use helpers from the environment the analysis ran in (BioMart retrieval, figure styling) that are not part of this repository, and their paths point to the original working folder. It shows exactly what was computed; to re-run a cell elsewhere, set `CS_WORKDIR` and replace those helpers.

## Results

| Article item | File |
|---|---|
| Figure 1 | `results/figures/fig1_gc_shift_tree.png` |
| Figure 2 | `results/figures/fig2_null_calibration.png` |
| Figure 3 | `results/figures/fig3_dose_response.png` |
| Figure 4 | `results/figures/fig4_membrane_codon_robustness.png` |
| Table 1 | `results/tables/table1_null_calibration.csv` |
| Table 2 | `results/tables/table2_stem_direction.csv` |
| Extended Data Table 1 | `results/tables/table3_robustness.csv` |
| Supplementary Figs. 1–5 | `results/figures/figS1_*.png` to `figS5_*.png` |
| Supplementary Data 1–3 | `results/supplementary_data/` |

`results/analysis/` holds the other result tables: null calibration, residue gains, projections on GC and variant tension, per-branch shifts, dose-response, robustness, codon-level statistics and figure source data. The notebook shows the cell that wrote each file.

## Code

| File | Role |
|---|---|
| `dirflux.py` | Polarised substitution counts on a rooted tree, the exact gradient and cyclic decomposition, the R0/R1/R2 nulls and column statistics (entropy, variant tension) |
| `codonflux.py` | 61-state versions of the `dirflux` routines and the Goldman–Yang codon model |
| `pipeline.py` | Family assembly and QC, PREQUAL and MAFFT alignment, column filtering, tree pruning, IQ-TREE output parsing |
| `align_driver.py`, `clean_families.py`, `species_tree.py`, `fit_driver.py` | Alignment, cleanup, species tree and per-family fits |
| `count_worker.py`, `count_worker_v2.py` | Per-family counts with nulls (v2 adds R2-split, per-branch counts and alternative rootings) |
| `analysis.py`, `projections.py`, `branches.py`, `final_analysis.py`, `results_tables.py` | Pooling, projections on residue properties, per-branch analysis and result tables |
| `codon_prep.py`, `codon_fit.py`, `codon_count.py`, `codon_analysis.py`, `codon_final.py` | Codon-level analysis |
| `treeplot.py` | Tree drawing for Figure 1 |
| `run_*.sh` | Launch scripts, as described above |

The files are the versions in use at the end of the analysis; each earlier version, as written, appears in the notebook record. One change was made for portability: `pipeline.env_bin()` also looks for the external programs in `$TOOLS_BIN` and on `PATH`.

## Use of a large language model

The analysis code, figures and manuscript text were produced with Claude (Anthropic) under the authors' direction, as described in the article's Methods.

## License and citation

The code is released under the MIT License (`LICENSE`). If you use the code or results, please cite the article (`CITATION.cff`). Data retrieved from Ensembl and UniProt remain subject to those resources' terms of use.

Contact: Alper Karagöl (akaragol@mit.edu)
