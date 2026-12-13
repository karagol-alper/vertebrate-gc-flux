
"""Per-family polarised counts with R0/R1 parametric-bootstrap nulls.
Usage: python count_worker.py CONFIG.json WORKER_INDEX N_WORKERS"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dirflux as df
import pipeline as pl

def tm_groups(hpos, tm_intervals, mapped):
    g = np.zeros(len(hpos), int)               # 0 = soluble (non-TM)
    if not mapped:
        g[:] = 2                               # 2 = unknown mapping
        return g
    for (a, b) in tm_intervals:
        g[(np.array(hpos) >= a) & (np.array(hpos) <= b)] = 1
    return g

def process(fid, i, cfg, S):
    out_path = os.path.join(cfg["count_dir"], f"{fid}.npz")
    if os.path.exists(out_path):
        return "exists"
    seqs = pl.read_fasta(os.path.join(cfg["aln_dir"], f"{fid}.fa"))
    meta = json.load(open(os.path.join(cfg["aln_dir"], f"{fid}.json")))
    iq = pl.parse_iqtree(os.path.join(cfg["fit_dir"], f"{fid}.iqtree"))
    nwk = open(os.path.join(cfg["fit_dir"], f"{fid}.treefile")).read()
    names = list(seqs)
    rows = {n: k for k, n in enumerate(names)}
    X = df.encode(seqs, names)
    C = X.shape[1]
    if cfg.get("rooting", "outgroup") == "midpoint":
        T = df.Tree(df.midpoint_newick(nwk)); T.og_node = T.tip_index["cmilii"]
    else:
        T = df.Tree(nwk, outgroup="cmilii")
    clades = [(L, set(v)) for L, v in cfg["clades"]]
    lab = df.label_branches(T, clades, default=0) * 2 + T.is_tip.astype(int)   # lineage*2 + terminal
    nlab = 2 * (1 + max(L for L, _ in clades))
    tmg = tm_groups(meta["hpos"], meta.get("tm", []), meta.get("tm_mapped", False))
    f, logk, H = df.column_stats(X)
    ent = np.digitize(H, [0.5, 1.5])            # 0: H<=0.5, 1: 0.5<H<=1.5, 2: H>1.5 bits
    grp = tmg * 3 + ent                         # 9 strata: (soluble, TM, unmapped) x entropy bin
    pi = df.empirical_pi(X)
    model = df.RevModel(S, pi)
    if iq.get("freerate_r"):
        rates = np.array(iq["freerate_r"]); weights = np.array(iq["freerate_w"]); weights /= weights.sum()
    else:
        rates, weights = df.gamma_rates(iq["alpha"], 4)
    skip = [T.og_node]
    obs = df.reconstruct(T, X, rows, model, rates, weights, branch_label=lab, n_labels=nlab,
                         col_group=grp, n_groups=9, count_skip=skip, want_root_post=True, want_site=True)
    R = cfg["R"]
    nulls = {}
    for code, nm in ((0, "R0"), (1, "R1")):
        lab_rep = np.zeros((R, nlab, 20, 20), np.float32)
        grp_rep = np.zeros((R, 9, 20, 20), np.float32)
        for r in range(R):
            rng = np.random.default_rng([cfg["seed"], i, r, code])
            Xs = df.simulate(T, model, rates, weights, C, rng,
                             root_post=(obs["root_post"] if code == 1 else None), rows=rows, X_obs=X)
            m2 = df.RevModel(S, df.empirical_pi(Xs))
            o2 = df.reconstruct(T, Xs, rows, m2, rates, weights, branch_label=lab, n_labels=nlab,
                                col_group=grp, n_groups=9, count_skip=skip)
            lab_rep[r] = o2["N"].sum(1)
            grp_rep[r] = o2["N"].sum(0)
        nulls[nm] = (lab_rep, grp_rep)
    # R2: site-heterogeneous stationary reversible null
    R2 = cfg.get("R2", 10)
    cnt = np.stack([np.bincount(X[:, c][X[:, c] >= 0], minlength=20) for c in range(C)]).astype(float)
    Pi = (cnt + pi[None, :]) / (cnt.sum(1, keepdims=True) + 1.0)
    fac = df.site_models(S, Pi)
    kpost = obs["root_post"].sum(2).T                     # (C, K) posterior of rate category
    nsub_obs = float(obs["N"].sum())
    def r2_sim(rng, scale):
        kc = np.minimum((rng.random(C)[:, None] > np.cumsum(kpost, 1)).sum(1), len(rates) - 1)
        return df.simulate_sitewise(T, fac, Pi, np.asarray(rates)[kc] * scale, rng, rows, X)
    scale = 1.0                                           # match reconstructed substitutions (3 steps)
    for it in range(3):
        rng = np.random.default_rng([cfg["seed"], i, 999, it])
        Xs = r2_sim(rng, scale)
        ns = float(df.reconstruct(T, Xs, rows, df.RevModel(S, df.empirical_pi(Xs)), rates, weights,
                                  count_skip=skip)["N"].sum())
        scale = float(np.clip(scale * nsub_obs / max(ns, 1e-9), 0.2, 20.0))
    lab_rep = np.zeros((R2, nlab, 20, 20), np.float32); grp_rep = np.zeros((R2, 9, 20, 20), np.float32)
    for r in range(R2):
        rng = np.random.default_rng([cfg["seed"], i, r, 2])
        Xs = r2_sim(rng, scale)
        m2 = df.RevModel(S, df.empirical_pi(Xs))
        o2 = df.reconstruct(T, Xs, rows, m2, rates, weights, branch_label=lab, n_labels=nlab,
                            col_group=grp, n_groups=9, count_skip=skip)
        lab_rep[r] = o2["N"].sum(1); grp_rep[r] = o2["N"].sum(0)
    nulls["R2"] = (lab_rep, grp_rep)
    np.savez_compressed(out_path,
        N_obs=obs["N"].astype(np.float32), site_changes=obs["site_changes"].astype(np.float32),
        H=H.astype(np.float32), logk=logk.astype(np.float32), hpos=np.array(meta["hpos"]), grp=grp,
        R0_lab=nulls["R0"][0], R0_grp=nulls["R0"][1], R1_lab=nulls["R1"][0], R1_grp=nulls["R1"][1],
        R2_lab=nulls["R2"][0], R2_grp=nulls["R2"][1],
        logL=obs["logL"], logL_iqtree=iq["logL"] if iq["logL"] is not None else np.nan,
        rates=rates, weights=weights, pi=pi, n_taxa=len(names), n_cols=C,
        tree_length=float(T.blen.sum()), og_blen=float(T.blen[T.og_node]), r2_scale=scale)
    return "ok"

if __name__ == "__main__":
    cfg = json.load(open(sys.argv[1])); w, nw = int(sys.argv[2]), int(sys.argv[3])
    S, _ = df.read_paml_dat(cfg["matrix"])
    fams = cfg["families"][w::nw]
    t0 = time.time(); done = 0
    for j, fid in enumerate(fams):
        i = cfg["families"].index(fid)
        try:
            st = process(fid, i, cfg, S)
        except Exception as e:
            st = f"error {type(e).__name__}: {e}"
        done += 1
        if st != "exists":
            print(f"[w{w}] {done}/{len(fams)} {fid} {st} {time.time()-t0:.0f}s", flush=True)
