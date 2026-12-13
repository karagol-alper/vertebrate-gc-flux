"""Codon-level polarised counts for the CDS subset, with a site-heterogeneous stationary
reversible codon null (R2c), calibrated separately on internal and terminal branches.
Usage: python codon_count.py WORKER N_WORKERS"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dirflux as df
import codonflux as cf
import pipeline as pl

CACHE = os.path.join(os.environ["CS_WORKDIR"], ".cache")
ALN = os.path.join(CACHE, "cds", "aln"); FIT = os.path.join(CACHE, "cds", "fit"); OUT = os.path.join(CACHE, "cds", "counts")
os.makedirs(OUT, exist_ok=True)
CFG = json.load(open(os.path.join(CACHE, "cfg_main.json")))
R2C, SEED, PSEUDO = 20, 20261213, 1.0

def process(fid, i):
    out = os.path.join(OUT, f"{fid}.npz")
    if os.path.exists(out):
        return "exists"
    fit = json.load(open(os.path.join(FIT, f"{fid}.done.json")))
    if fit.get("returncode", 1) != 0 or fit.get("kappa") is None:
        return "no fit"
    seqs = pl.read_fasta(os.path.join(FIT, f"{fid}.in.fa"))
    names = list(seqs); rows = {n: k for k, n in enumerate(names)}
    X = cf.encode_codons(seqs, names); C = X.shape[1]
    T = df.Tree(open(os.path.join(FIT, f"{fid}.treefile")).read(), outgroup="cmilii")
    clades = [(L, set(v)) for L, v in CFG["clades"]]
    lab = df.label_branches(T, clades, default=0) * 2 + T.is_tip.astype(int)
    S = cf.gy_exchange(fit["kappa"], fit["omega"]); pi = cf.f3x4(X)
    model = df.RevModel(S, pi)
    rates, weights = df.gamma_rates(fit["alpha"], 4)
    skip = [T.og_node]
    obs = cf.reconstruct_k(T, X, rows, model, rates, weights, branch_label=lab, n_labels=14,
                           count_skip=skip, want_root_post=True)
    N_obs = obs["N"][:, 0]                                   # (14, 61, 61)
    cnt = np.zeros((C, cf.NC))
    for c in range(C):
        v = X[:, c][X[:, c] >= 0]
        cnt[c] = np.bincount(v, minlength=cf.NC)
    Pi = (cnt + PSEUDO * pi[None, :]) / (cnt.sum(1, keepdims=True) + PSEUDO)
    fac = cf.site_models_k(S, Pi)
    kpost = obs["root_post"].sum(2).T
    term = T.is_tip.astype(int); blen0 = T.blen.copy()
    obs_it = np.array([N_obs[0::2].sum(), N_obs[1::2].sum()])
    def sim(rng, sc):
        T.blen = blen0 * np.where(term == 1, sc[1], sc[0])
        kc = np.minimum((rng.random(C)[:, None] > np.cumsum(kpost, 1)).sum(1), len(rates) - 1)
        Xs = cf.simulate_sitewise_k(T, fac, Pi, np.asarray(rates)[kc], rng, rows, X)
        T.blen = blen0
        return Xs
    def count(Xs):
        m2 = df.RevModel(S, cf.f3x4(Xs))
        return cf.reconstruct_k(T, Xs, rows, m2, rates, weights, branch_label=lab, n_labels=14, count_skip=skip)["N"][:, 0]
    sc = np.array([1.0, 1.0])
    for it in range(3):
        Nn = count(sim(np.random.default_rng([SEED, i, 999, it]), sc))
        sim_it = np.array([Nn[0::2].sum(), Nn[1::2].sum()])
        sc = np.clip(sc * obs_it / np.maximum(sim_it, 1e-9), 0.2, 20.0)
    reps = np.zeros((R2C, 2, cf.NC, cf.NC), np.float32)
    for r in range(R2C):
        Nn = count(sim(np.random.default_rng([SEED, i, r, 2]), sc))
        reps[r, 0] = Nn[0::2].sum(0); reps[r, 1] = Nn[1::2].sum(0)
    np.savez_compressed(out, N_obs=N_obs.astype(np.float32), R2c=reps, logL=obs["logL"], logL_iqtree=fit["logL"],
                        kappa=fit["kappa"], omega=fit["omega"], alpha=fit["alpha"], scales=sc, n_cols=C, n_taxa=len(names))
    return f"ok logL {obs['logL']:.2f} (IQ-TREE {fit['logL']:.2f}) scales {np.round(sc, 2).tolist()}"

if __name__ == "__main__":
    w, nw = int(sys.argv[1]), int(sys.argv[2])
    sub = json.load(open(os.path.join(CACHE, "cds", "subset150.json")))
    t0 = time.time()
    for k, fid in enumerate(sub[w::nw]):
        if not os.path.exists(os.path.join(FIT, f"{fid}.done.json")):
            print(fid, "no fit yet", flush=True); continue
        try:
            st = process(fid, sub.index(fid))
        except Exception as e:
            st = f"error {type(e).__name__}: {e}"
        print(f"[w{w}] {k + 1} {fid} {st} {time.time() - t0:.0f}s", flush=True)
