
"""Concatenate the first N aligned families into a supermatrix and infer the species
tree with IQ-TREE under the NCBI Taxonomy constraint.
Usage: python species_tree.py N"""
import os, sys, json, subprocess, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as pl
CACHE = os.path.join(os.environ["CS_WORKDIR"], ".cache"); ALN = os.path.join(CACHE, "aln"); OUT = os.path.join(CACHE, "sptree")
os.makedirs(OUT, exist_ok=True)
N = int(sys.argv[1])
order = json.load(open(os.path.join(CACHE, "families.json")))["sample_order"]
fams = [f for f in order if os.path.exists(os.path.join(ALN, f + ".json"))][:N]
json.dump(fams, open(os.path.join(OUT, "sptree_families.json"), "w"))
SPECIES = json.load(open(os.path.join(CACHE, "biomart", "species.json"))); allsp = [s for v in SPECIES.values() for s in v]
rows = {s: [] for s in allsp}
for f in fams:
    A = pl.read_fasta(os.path.join(ALN, f + ".fa")); L = len(next(iter(A.values())))
    for s in allsp:
        rows[s].append(A.get(s, "-" * L))
pl.write_fasta({s: "".join(v) for s, v in rows.items()}, os.path.join(OUT, "super.fa"))
print("supermatrix:", len(allsp), "taxa x", sum(len(pl.read_fasta(os.path.join(ALN, f + ".fa"))["hsapiens"]) for f in fams), "columns", flush=True)
BIN = pl.env_bin(); t0 = time.time()
r = subprocess.run([os.path.join(BIN, "iqtree2"), "-s", os.path.join(OUT, "super.fa"), "-m", "LG+F+G4",
                    "-g", os.path.join(CACHE, "constraint.nwk"), "-nt", sys.argv[2] if len(sys.argv) > 2 else "2", "--prefix", os.path.join(OUT, "sptree"),
                    "-seed", "1", "-quiet", "-redo"], capture_output=True, text=True)
print("iqtree exit", r.returncode, round(time.time() - t0), "s", r.stderr[-500:], flush=True)
print(open(os.path.join(OUT, "sptree.treefile")).read())
