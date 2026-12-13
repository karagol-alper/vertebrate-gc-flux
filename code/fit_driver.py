
"""IQ-TREE on a fixed (pruned) species topology, per family.
Usage: python fit_driver.py MODE MODEL_OR_SET OUTDIR FAMLIST.json SPECIES_TREE [N_PROC]
MODE = fit  : MODEL_OR_SET is a model string, e.g. JTT+F+G4
MODE = test : MODEL_OR_SET is ignored; ModelFinder over LG,JTT,WAG x F x G4,R4"""
import os, sys, json, subprocess, time, re
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as pl

CACHE = os.path.join(os.environ["CS_WORKDIR"], ".cache"); ALN = os.path.join(CACHE, "aln")

def one(args):
    mode, model, outdir, fid, sptree, BIN = args
    pref = os.path.join(outdir, fid)
    if os.path.exists(pref + ".iqtree"):
        return fid, "exists"
    seqs = pl.read_fasta(os.path.join(ALN, f"{fid}.fa"))
    tr = pl.prune_newick(sptree, set(seqs))
    open(pref + ".topo.nwk", "w").write(tr)
    cmd = [os.path.join(BIN, "iqtree2"), "-s", os.path.join(ALN, f"{fid}.fa"), "-te", pref + ".topo.nwk",
           "-nt", "1", "--prefix", pref, "-quiet", "-redo", "-seed", "1"]
    if mode == "fit":
        cmd += ["-m", model]
    else:
        cmd += ["-m", "TESTONLY", "-mset", "LG,JTT,WAG", "-mfreq", "F", "-mrate", "G,R", "-cmin", "4", "-cmax", "4"]
    r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    for ext in (".ckp.gz", ".log", ".mldist", ".model.gz", ".uniqueseq.phy", ".bionj"):
        p = pref + ext
        if os.path.exists(p) and ext != ".log": os.remove(p)
    return fid, ("ok" if r.returncode == 0 else "error " + r.stderr[-300:])

if __name__ == "__main__":
    mode, model, outdir, famlist, sptree_path = sys.argv[1:6]
    nproc = int(sys.argv[6]) if len(sys.argv) > 6 else 2
    os.makedirs(outdir, exist_ok=True)
    fams = json.load(open(famlist))
    sptree = open(sptree_path).read().strip()
    BIN = pl.env_bin()
    t0 = time.time(); res = {}
    with ProcessPoolExecutor(nproc) as ex:
        for k, (fid, st) in enumerate(ex.map(one, [(mode, model, outdir, f, sptree, BIN) for f in fams])):
            res[fid] = st
            if (k + 1) % 100 == 0: print(f"{k+1}/{len(fams)} {time.time()-t0:.0f}s", flush=True)
    bad = {k: v for k, v in res.items() if not v in ("ok", "exists")}
    print("DONE", len(res), "families,", len(bad), "errors in", round(time.time() - t0), "s", flush=True)
    if bad: print(list(bad.items())[:5])
