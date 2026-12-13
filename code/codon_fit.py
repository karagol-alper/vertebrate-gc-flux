"""Goldman-Yang codon model (GY+F3x4+G4) per family on the fixed species topology, with the
protein-fit branch lengths rescaled by one factor (IQ-TREE -blscale).
Usage: python codon_fit.py WORKER N_WORKERS"""
import os, sys, json, re, subprocess, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as pl
import dirflux as df


def prune_bl(nwk, keep):
    """Newick of the subtree spanning `keep`, branch lengths merged across removed nodes."""
    names, children, blen = df.parse_newick(nwk)
    def rec(u):
        if not children[u]:
            return (names[u], blen[u]) if names[u] in keep else (None, 0.0)
        subs = [x for x in (rec(v) for v in children[u]) if x[0] is not None]
        if not subs:
            return (None, 0.0)
        if len(subs) == 1:
            return (subs[0][0], subs[0][1] + blen[u])
        return ("(" + ",".join(f"{a}:{b:.10g}" for a, b in subs) + ")", blen[u])
    return rec(0)[0] + ";"

CACHE = os.path.join(os.environ["CS_WORKDIR"], ".cache")
ALN = os.path.join(CACHE, "cds", "aln"); FIT = os.path.join(CACHE, "cds", "fit"); os.makedirs(FIT, exist_ok=True)

def parse(prefix):
    t = open(prefix + ".iqtree").read(); lg = open(prefix + ".log").read() if os.path.exists(prefix + ".log") else ""
    g = lambda pat, txt: (float(re.search(pat, txt).group(1)) if re.search(pat, txt) else None)
    return {"logL": g(r"Log-likelihood of the tree:\s+(-?[\d.]+)", t),
            "kappa": g(r"Transition/transversion ratio \(kappa\):\s+([\d.eE+-]+)", lg),
            "omega": g(r"Nonsynonymous/synonymous ratio \(omega\):\s+([\d.eE+-]+)", lg),
            "alpha": g(r"Gamma shape alpha:\s+([\d.eE+-]+)", t)}

def main(w, nw):
    BIN = pl.env_bin()
    fams = sorted(f[:-5] for f in os.listdir(ALN) if f.endswith(".json"))[w::nw]
    for fid in fams:
        pre = os.path.join(FIT, fid)
        if os.path.exists(pre + ".done.json"):
            continue
        try:
            os.close(os.open(pre + ".lock", os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        rep = json.load(open(os.path.join(ALN, f"{fid}.json")))
        ok = [n for n, s in rep["species"].items() if s == "ok"]
        if len(ok) < 20 or "cmilii" not in ok:
            json.dump({"skipped": "too few species with CDS"}, open(pre + ".done.json", "w")); continue
        seqs = pl.read_fasta(os.path.join(ALN, f"{fid}.codon.fa"))
        pl.write_fasta({n: seqs[n] for n in ok}, pre + ".in.fa")
        nwk = open(os.path.join(CACHE, "fit", f"{fid}.treefile")).read()
        open(pre + ".in.nwk", "w").write(prune_bl(nwk, set(ok)))
        t0 = time.time()
        r = subprocess.run([os.path.join(BIN, "iqtree2"), "-s", pre + ".in.fa", "-st", "CODON", "-m", "GY+F3x4+G4",
                            "-t", pre + ".in.nwk", "--tree-fix", "-blscale", "-nt", "1", "--prefix", pre, "-quiet", "-redo"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        res = parse(pre) if os.path.exists(pre + ".iqtree") else {}
        res.update({"seconds": round(time.time() - t0, 1), "n_species": len(ok), "returncode": r.returncode,
                    "stderr": r.stderr[-300:] if r.returncode else ""})
        json.dump(res, open(pre + ".done.json", "w"))
        print(fid, res, flush=True)

if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
