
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
    pb = bool(cfg.get("per_branch", False))
    obs = df.reconstruct(T, X, rows, model, rates, weights, branch_label=lab, n_labels=nlab,
                         col_group=grp, n_groups=9, count_skip=skip, want_root_post=True, want_site=True,
                         per_branch=pb)
    if pb:
        bnodes = [v for v in range(T.n) if v != T.root and v not in skip]
        br_keys = np.array([",".join(sorted(T.descendants_tips(v))) for v in bnodes])
        Nb_obs = obs["Nb"][bnodes].astype(np.float32)
    R = cfg["R"]
    nulls = {}
    want = cfg.get("nulls", ["R0", "R1", "R2"])
    for code, nm in ((0, "R0"), (1, "R1")):
        if nm not in want:
            nulls[nm] = (np.zeros((0, nlab, 20, 20), np.float32), np.zeros((0, 9, 20, 20), np.float32)); continue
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
    a2 = float(cfg.get("r2_pseudo", 1.0))
    Pi = (cnt + a2 * pi[None, :]) / (cnt.sum(1, keepdims=True) + a2)
    fac = df.site_models(S, Pi)
    kpost = obs["root_post"].sum(2).T                     # (C, K) posterior of rate category
    term = T.is_tip.astype(int)
    labN = obs["N"].sum((1, 2, 3))                        # per label
    obs_it = np.array([labN[0::2].sum(), labN[1::2].sum()])   # internal, terminal
    blen0 = T.blen.copy()
    split = bool(cfg.get("r2_split", False))
    def r2_sim(rng, sc):
        T.blen = blen0 * np.where(term == 1, sc[1], sc[0]) if split else blen0 * sc[0]
        kc = np.minimum((rng.random(C)[:, None] > np.cumsum(kpost, 1)).sum(1), len(rates) - 1)
        Xs_ = df.simulate_sitewise(T, fac, Pi, np.asarray(rates)[kc], rng, rows, X)
        T.blen = blen0
        return Xs_
    sc = np.array([1.0, 1.0])                             # match reconstructed substitutions (3 steps)
    for it in range(3):
        rng = np.random.default_rng([cfg["seed"], i, 999, it])
        Xs = r2_sim(rng, sc)
        Nn = df.reconstruct(T, Xs, rows, df.RevModel(S, df.empirical_pi(Xs)), rates, weights,
                            branch_label=lab, n_labels=nlab, count_skip=skip)["N"].sum((1, 2, 3))
        sim_it = np.array([Nn[0::2].sum(), Nn[1::2].sum()])
        if split:
            sc = np.clip(sc * obs_it / np.maximum(sim_it, 1e-9), 0.2, 20.0)
        else:
            sc = np.clip(sc * obs_it.sum() / max(sim_it.sum(), 1e-9), 0.2, 20.0); sc[1] = sc[0]
    scale = float(sc[0])
    lab_rep = np.zeros((R2, nlab, 20, 20), np.float32); grp_rep = np.zeros((R2, 9, 20, 20), np.float32)
    if pb:
        br_d = np.zeros((R2, len(bnodes), 20), np.float32); br_n = np.zeros((R2, len(bnodes)), np.float32)
    for r in range(R2):
        rng = np.random.default_rng([cfg["seed"], i, r, 2])
        Xs = r2_sim(rng, sc)
        m2 = df.RevModel(S, df.empirical_pi(Xs))
        o2 = df.reconstruct(T, Xs, rows, m2, rates, weights, branch_label=lab, n_labels=nlab,
                            col_group=grp, n_groups=9, count_skip=skip, per_branch=pb)
        lab_rep[r] = o2["N"].sum(1); grp_rep[r] = o2["N"].sum(0)
        if pb:
            Nbr = o2["Nb"][bnodes]
            br_d[r] = (Nbr - np.transpose(Nbr, (0, 2, 1))).sum(2); br_n[r] = Nbr.sum((1, 2))
    nulls["R2"] = (lab_rep, grp_rep)
    extra = dict(br_keys=br_keys, br_blen=T.blen[bnodes].astype(np.float32), Nb_obs=Nb_obs, Nb_R2_d=br_d, Nb_R2_n=br_n) if pb else {}
    np.savez_compressed(out_path, **extra,
        N_obs=obs["N"].astype(np.float32), site_changes=obs["site_changes"].astype(np.float32),
        H=H.astype(np.float32), logk=logk.astype(np.float32), hpos=np.array(meta["hpos"]), grp=grp,
        R0_lab=nulls["R0"][0], R0_grp=nulls["R0"][1], R1_lab=nulls["R1"][0], R1_grp=nulls["R1"][1],
        R2_lab=nulls["R2"][0], R2_grp=nulls["R2"][1],
        logL=obs["logL"], logL_iqtree=iq["logL"] if iq["logL"] is not None else np.nan,
        rates=rates, weights=weights, pi=pi, n_taxa=len(names), n_cols=C,
        tree_length=float(T.blen.sum()), og_blen=float(T.blen[T.og_node]), r2_scale=scale, r2_scales=sc)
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
