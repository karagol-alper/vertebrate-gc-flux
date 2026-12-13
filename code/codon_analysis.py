"""Codon-level analysis: flux decomposition at 61 states, lumped to 20 amino acids,
and GC projections for synonymous and non-synonymous changes."""
import os
import numpy as np
import codonflux as cf

GC = np.array([[c[k] in "GC" for k in range(3)] for c in cf.CODONS], float)    # (61, 3)
GC3, GC12 = GC[:, 2], GC[:, :2].mean(1)
SYN = (cf.CODON_AA[:, None] == cf.CODON_AA[None, :]) & ~np.eye(cf.NC, dtype=bool)
NONSYN = (cf.CODON_AA[:, None] != cf.CODON_AA[None, :])


def load(count_dir, fams):
    """Pooled observed counts (14 labels) and pooled null replicates (R, 2 sets: internal, terminal)."""
    O, R, per, meta = None, None, {}, []
    for fid in fams:
        p = os.path.join(count_dir, fid + ".npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        No = z["N_obs"].astype(float); Rc = z["R2c"].astype(float)
        O = No.copy() if O is None else O + No
        R = Rc.copy() if R is None else R + Rc
        per[fid] = (No, Rc)
        meta.append({"fid": fid, "logL": float(z["logL"]), "logL_iqtree": float(z["logL_iqtree"]), "kappa": float(z["kappa"]),
                     "omega": float(z["omega"]), "alpha": float(z["alpha"]), "n_cols": int(z["n_cols"]),
                     "scale_internal": float(z["scales"][0]), "scale_terminal": float(z["scales"][1])})
    return O, R, per, meta


def decomp(J, M):
    n = J.shape[0]; iu = np.triu_indices(n, 1); ok = M[iu] > 0
    B = float(np.sum(J[iu][ok] ** 2 / M[iu][ok]))
    d = J.sum(1); Lap = np.diag(M.sum(1)) - M; phi = np.linalg.pinv(Lap) @ d
    Bcomp = float(d @ phi)
    return B, Bcomp, B - Bcomp, phi


def corrected(N_obs, N_null, scale_null=True):
    """Observed net flux minus the null's mean net flux (optionally scaled to the observed number of
    substitutions), decomposed with observed exchange totals; calibrated leave-one-out on the null."""
    N = N_obs.copy(); np.fill_diagonal(N, 0.0)
    M = N + N.T; J = N - N.T
    Nn = [x.copy() for x in N_null]
    for x in Nn:
        np.fill_diagonal(x, 0.0)
    Js = np.array([x - x.T for x in Nn]); ns = np.array([x.sum() for x in Nn]); R = len(Js)
    k = N.sum() / ns.mean() if scale_null else 1.0
    obs = decomp(J - k * Js.mean(0), M)
    ref = np.array([decomp(Js[r] - (Js.sum(0) - Js[r]) / (R - 1), M)[:3] for r in range(R)])
    out = {"phi": obs[3], "n_obs": float(N.sum()), "n_null": float(ns.mean()), "scale": float(k)}
    for i, nm in enumerate(("B", "Bcomp", "Bcyc")):
        v = ref[:, i]
        out[nm] = obs[i]; out[nm + "_noise"] = float(v.mean()); out[nm + "_noise_sd"] = float(v.std(ddof=1))
        out[nm + "_z"] = float((obs[i] - v.mean()) / v.std(ddof=1)); out[nm + "_x"] = float(obs[i] / v.mean())
    return out


def gc_index(N, v, mask):
    """Mean change of codon property v per substitution, over the codon pairs in mask."""
    N = N * mask
    dv = v[None, :] - v[:, None]
    n = N.sum()
    return float((N * dv).sum() / n) if n > 0 else np.nan, float(n)


def gc_table(O_set, R_set):
    """GC3 change per synonymous substitution and GC12 change per non-synonymous substitution,
    observed vs null replicates (null scaled per substitution, so no count matching is needed)."""
    rows = {}
    for nm, v, mask in (("GC3 per synonymous change", GC3, SYN), ("GC12 per non-synonymous change", GC12, NONSYN),
                        ("GC3 per non-synonymous change", GC3, NONSYN)):
        io, n = gc_index(O_set, v, mask)
        ir = np.array([gc_index(x, v, mask)[0] for x in R_set])
        rows[nm] = {"obs": io, "null_mean": float(ir.mean()), "null_sd": float(ir.std(ddof=1)),
                    "diff": io - float(ir.mean()), "z": (io - ir.mean()) / ir.std(ddof=1), "n_sub": n}
    return rows
