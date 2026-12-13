
"""Pre-specified result tables for H1-H4 from the aggregated counts."""
import numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr
import dirflux as df
import analysis as an

AA = list(df.AA)

def lab_index(nlin=7, terminal=None, lineages=None):
    idx = []
    for L in range(nlin):
        if lineages is not None and L not in lineages: continue
        for t in (0, 1):
            if terminal is not None and t != terminal: continue
            idx.append(2 * L + t)
    return idx

def counts_lab(A, idx):
    return A["obs_lab_grp"][idx].sum((0, 1))

def nulls_lab(A, nl, idx):
    return A[f"{nl}_lab"][:, idx].sum(1)

def table_h1(A):
    rows = an.headline_rows(A, "all branches, all columns")
    rows += [dict(r, set="internal branches") for r in _rows(A, lab_index(terminal=0))]
    rows += [dict(r, set="terminal branches") for r in _rows(A, lab_index(terminal=1))]
    return pd.DataFrame(rows)

def _rows(A, idx, nulls=an.NULLS):
    No = counts_lab(A, idx); out = []
    for nl in nulls:
        c = an.compare(No, nulls_lab(A, nl, idx))
        for k in ("B", "Bcomp", "Bcyc"):
            out.append({"null": nl, "statistic": k, "observed": c[k]["obs"], "null_mean": c[k]["null_mean"],
                        "null_sd": c[k]["null_sd"], "z": c[k]["z"], "ratio": c[k]["ratio"], "P_emp": c[k]["P_emp"],
                        "n_sub_obs": c["nsub"], "n_sub_null": c["nsub_null"]})
    return out

def residue_table(No, Nnull_reps, label):
    """Net loss d_x and potentials, observed and null-corrected, with null SD."""
    c = an.compare(No, Nnull_reps)
    cf = an.corrected_flux(No, Nnull_reps)
    dz = (c["d_obs"] - c["d_null_mean"]) / c["d_null_sd"]
    M = df.flux_stats(No)["M"]
    return pd.DataFrame({"set": label, "aa": AA, "d_obs": c["d_obs"], "d_null_mean": c["d_null_mean"], "d_null_sd": c["d_null_sd"],
                         "d_corrected": cf["d"], "z_d": dz, "phi_corrected": cf["phi"], "gain_per_1k_exchanges": -1000 * cf["d"] / M.sum(1),
                         "exchanges": M.sum(1)})

def predictor_correlations(res, props, value="gain_per_1k_exchanges"):
    p = props.set_index("aa").loc[AA]
    out = []
    for col in ["codon_GC12", "codon_GC_all", "KD_hydropathy", "cost_AkashiGojobori2002", "Trifonov2004_rank"]:
        rho, P = spearmanr(res[value].values, p[col].values)
        out.append({"predictor": col, "spearman_rho": rho, "P": P})
    return pd.DataFrame(out)

def jordan_check(res, props, value="gain_per_1k_exchanges"):
    p = props.set_index("aa").loc[AA]
    g = res.set_index("aa")[value]
    cls = p["Jordan2005_class"]
    return {"gainers_mean": float(g[cls == "gainer"].mean()), "losers_mean": float(g[cls == "loser"].mean()),
            "gainers_positive": int((g[cls == "gainer"] > 0).sum()), "losers_negative": int((g[cls == "loser"] < 0).sum())}

def tv_vs_flux(lam, res, value="gain_per_1k_exchanges"):
    r1, p1 = spearmanr(lam, res[value].values)
    return {"spearman_lambda_vs_gain": r1, "P": p1}


def family_consistency(A, nl="R2", pooled_gain=None):
    """Per-family null-corrected net gain of each residue; fraction of families gaining each residue,
    and leave-one-out correlation of each family's gain vector with the pooled gain vector."""
    obs = A["fam_tot"]; reps = A[f"{nl}_famtot"]
    F = obs.shape[0]
    gains = np.zeros((F, 20)); weights = np.zeros(F)
    for f in range(F):
        so = df.flux_stats(obs[f]); dn = np.mean([df.flux_stats(r)["d"] for r in reps[f]], axis=0)
        gains[f] = -(so["d"] - dn); weights[f] = so["M"].sum() / 2
    tot = gains.sum(0)
    loo_r = np.array([np.corrcoef(gains[f], tot - gains[f])[0, 1] if np.std(gains[f]) > 0 else np.nan for f in range(F)])
    frac_gain = (gains > 0).mean(0)
    return gains, loo_r, frac_gain

def pair_table(No, Nnull_reps, label):
    s = df.flux_stats(No)
    Jn = np.mean([df.flux_stats(n)["J"] for n in Nnull_reps], axis=0)
    Jsd = np.std([df.flux_stats(n)["J"] for n in Nnull_reps], axis=0, ddof=1)
    rows = []
    for i in range(20):
        for j in range(i + 1, 20):
            if s["M"][i, j] <= 0: continue
            rows.append({"set": label, "x": AA[i], "y": AA[j], "N_xy": No[i, j], "N_yx": No[j, i], "M": s["M"][i, j],
                         "J_obs": s["J"][i, j], "J_null_mean": Jn[i, j], "J_null_sd": Jsd[i, j],
                         "z": (s["J"][i, j] - Jn[i, j]) / Jsd[i, j] if Jsd[i, j] > 0 else np.nan,
                         "A_obs": s["J"][i, j] / s["M"][i, j], "A_corrected": (s["J"][i, j] - Jn[i, j]) / s["M"][i, j]})
    return pd.DataFrame(rows)
