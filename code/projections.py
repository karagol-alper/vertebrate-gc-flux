"""Per-family projections of polarised counts onto residue properties.

For a count matrix N (x -> y), the mean change of a residue property v per
substitution is I = sum_xy N_xy (v_y - v_x) / sum_{x != y} N_xy.  With v the
codon GC12 of each amino acid, I is the mean change in first- and second-position
GC per amino-acid substitution.  Observed indices are compared with the same
index computed on stationary null replicates of the same family.
"""
import os
import numpy as np

OFF = ~np.eye(20, dtype=bool)


def load_sets(count_dir, fams, sets, null="R2"):
    """Observed counts and null replicates summed over label sets.

    sets: dict name -> list of branch-label indices.
    Returns (families found, set names, obs[F,S,20,20], null[F,S,R,20,20])."""
    names = list(sets)
    obs, nul, found = [], [], []
    for fid in fams:
        p = os.path.join(count_dir, fid + ".npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        No = z["N_obs"].sum(1)
        L = z[f"{null}_lab"]
        obs.append(np.stack([No[idx].sum(0) for idx in sets.values()]))
        nul.append(np.stack([L[:, idx].sum(1) for idx in sets.values()]))
        found.append(fid)
    return found, names, np.array(obs, dtype=np.float64), np.array(nul, dtype=np.float64)


def nsub(N):
    return (N * OFF).sum((-1, -2))


def proj_index(N, v):
    v = np.asarray(v, float)
    dv = (v[None, :] - v[:, None]) * OFF
    return (N * dv).sum((-1, -2)) / np.maximum(nsub(N), 1e-12)


def pooled_index(obs, nul, v, mask=None):
    """Index on counts pooled over families (mask), with null replicates pooled
    replicate by replicate.  Returns obs, null mean, null sd, z, n."""
    if mask is not None:
        obs, nul = obs[mask], nul[mask]
    O = obs.sum(0); R = nul.sum(0)
    io = float(proj_index(O, v)); ir = proj_index(R, v)
    sd = float(ir.std(ddof=1))
    return {"I_obs": io, "I_null_mean": float(ir.mean()), "I_null_sd": sd,
            "dI": io - float(ir.mean()), "z": (io - float(ir.mean())) / sd if sd > 0 else np.nan,
            "n_sub": float(nsub(O)), "n_fam": int(obs.shape[0])}


def wslope(x, y, w):
    w = w / w.sum(); mx = (w * x).sum(); my = (w * y).sum()
    return float((w * (x - mx) * (y - my)).sum() / (w * (x - mx) ** 2).sum())


def dose_response(obs, nul, v, x, nperm=10000, seed=1, nbins=4):
    """Family-level dose-response of the null-corrected index on covariate x.

    obs[F,20,20], nul[F,R,20,20], x[F].  Returns the weighted slope of
    dI = I_obs - mean I_null on x (weights = substitutions per family), its
    permutation P, a null-replicate calibration of the slope, Spearman rho,
    and pooled indices per quantile bin of x."""
    from scipy.stats import spearmanr
    rng = np.random.default_rng(seed)
    Io = proj_index(obs, v); In = proj_index(nul, v)
    dI = Io - In.mean(1); w = nsub(obs)
    good = np.isfinite(x) & (w > 0)
    xg, dg, wg = x[good], dI[good], w[good]
    b = wslope(xg, dg, wg)
    perm = np.array([wslope(rng.permutation(xg), dg, wg) for _ in range(nperm)])
    P_perm = float((1 + np.sum(np.abs(perm) >= abs(b))) / (1 + nperm))
    R = In.shape[1]
    b_null = []
    for r in range(R):
        loo = (In.sum(1) - In[:, r]) / (R - 1)
        b_null.append(wslope(xg, (In[:, r] - loo)[good], wg))
    b_null = np.array(b_null)
    rho, P_rho = spearmanr(xg, dg)
    edges = np.quantile(xg, np.linspace(0, 1, nbins + 1))
    bins = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, nbins - 1)
    per_bin = []
    for k in range(nbins):
        m = good & (bins == k)
        d = pooled_index(obs, nul, v, m)
        d.update({"bin": k + 1, "x_lo": float(edges[k]), "x_hi": float(edges[k + 1]),
                  "x_median": float(np.median(x[m]))})
        per_bin.append(d)
    return {"slope": b, "P_perm": P_perm, "slope_null_mean": float(b_null.mean()),
            "slope_null_sd": float(b_null.std(ddof=1)),
            "z_slope_vs_null": float((b - b_null.mean()) / b_null.std(ddof=1)) if R > 2 else np.nan,
            "spearman_rho": float(rho), "P_spearman": float(P_rho), "n_fam": int(good.sum()),
            "per_bin": per_bin, "dI": dI, "w": w}
