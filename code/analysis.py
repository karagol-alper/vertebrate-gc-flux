
"""Pooled analysis of per-family polarised counts (streaming aggregation)."""
import os, json
import numpy as np
import dirflux as df

NULLS = ("R0", "R1", "R2")

def aggregate(count_dir, fams, split_seed=7):
    rng = np.random.default_rng(split_seed)
    half = {f: int(h) for f, h in zip(fams, rng.permutation(len(fams)) % 2)}
    A = None
    meta, site = [], []
    for k, fid in enumerate(fams):
        p = os.path.join(count_dir, f"{fid}.npz")
        if not os.path.exists(p): continue
        z = np.load(p)
        No = z["N_obs"].astype(float)                     # (nlab, 9, 20, 20)
        if A is None:
            nlab = No.shape[0]
            A = {"obs_lab_grp": np.zeros_like(No), "fam_tot": [], "fam_lab": [], "fams": [],
                 "half_obs": np.zeros((2, 20, 20))}
            for nl in NULLS:
                R = z[f"{nl}_lab"].shape[0]
                A[f"{nl}_lab"] = np.zeros((R, nlab, 20, 20)); A[f"{nl}_grp"] = np.zeros((R, 9, 20, 20))
                A[f"{nl}_famtot"] = []; A[f"{nl}_half"] = np.zeros((2, R, 20, 20))
        A["obs_lab_grp"] += No
        tot = No.sum((0, 1)); A["fam_tot"].append(tot); A["fam_lab"].append(No.sum(1)); A["fams"].append(fid)
        A["half_obs"][half[fid]] += tot
        for nl in NULLS:
            L = z[f"{nl}_lab"].astype(float); G = z[f"{nl}_grp"].astype(float)
            A[f"{nl}_lab"] += L; A[f"{nl}_grp"] += G
            ft = L.sum(1); A[f"{nl}_famtot"].append(ft); A[f"{nl}_half"][half[fid]] += ft
        meta.append({"fid": fid, "logL": float(z["logL"]), "logL_iqtree": float(z["logL_iqtree"]),
                     "n_cols": int(z["n_cols"]), "n_taxa": int(z["n_taxa"]), "tree_length": float(z["tree_length"]),
                     "nsub": float(tot.sum()), "half": half[fid]})
        site.append({"H": z["H"], "logk": z["logk"], "site_changes": z["site_changes"], "grp": z["grp"]})
    for key in ["fam_tot", "fam_lab"] + [f"{nl}_famtot" for nl in NULLS]:
        A[key] = np.array(A[key])
    return A, meta, site

def compare(N_obs, N_null):
    """Observed flux statistics against null replicates (R, 20, 20)."""
    so = df.flux_stats(N_obs)
    sn = [df.flux_stats(n) for n in N_null]
    out = {}
    for k in ("B", "Bcomp", "Bcyc"):
        v = np.array([s[k] for s in sn])
        out[k] = {"obs": so[k], "null_mean": float(v.mean()), "null_sd": float(v.std(ddof=1)),
                  "z": float((so[k] - v.mean()) / v.std(ddof=1)), "P_emp": float((1 + np.sum(v >= so[k])) / (1 + len(v))),
                  "ratio": float(so[k] / v.mean())}
    d_null = np.array([s["d"] for s in sn]); phi_null = np.array([s["phi"] for s in sn])
    out["d_obs"] = so["d"]; out["d_null_mean"] = d_null.mean(0); out["d_null_sd"] = d_null.std(0, ddof=1)
    out["phi_obs"] = so["phi"]; out["phi_null_mean"] = phi_null.mean(0); out["phi_null_sd"] = phi_null.std(0, ddof=1)
    out["nsub"] = so["nsub"]; out["nsub_null"] = float(np.mean([s["nsub"] for s in sn]))
    return out

def corrected_flux(N_obs, N_null):
    """Net flux after subtracting the null's expected net flux (bias correction), decomposed
    with the observed exchange totals."""
    so = df.flux_stats(N_obs)
    Jn = np.mean([df.flux_stats(n)["J"] for n in N_null], axis=0)
    J = so["J"] - Jn
    M = so["M"]
    iu = np.triu_indices(20, 1); ok = M[iu] > 0
    B = float(np.sum(J[iu][ok] ** 2 / M[iu][ok]))
    d = J.sum(1); Lap = np.diag(M.sum(1)) - M; phi = np.linalg.pinv(Lap) @ d
    Bcomp = float(d @ phi); G = M * (phi[:, None] - phi[None, :]); C = J - G
    Bcyc = float(np.sum(C[iu][ok] ** 2 / M[iu][ok]))
    return {"J": J, "M": M, "d": d, "phi": phi - phi.mean(), "B": B, "Bcomp": Bcomp, "Bcyc": Bcyc, "Cyc": C, "G": G}


def null_reps(A, nl, kind="tot", idx=None):
    if kind == "tot":
        return A[f"{nl}_lab"].sum(1)
    if kind == "lab":
        return A[f"{nl}_lab"][:, idx]
    if kind == "grp":
        G = A[f"{nl}_grp"]
        return G[:, idx].sum(1) if np.ndim(idx) else G[:, idx]

def obs_counts(A, kind="tot", idx=None):
    O = A["obs_lab_grp"]
    if kind == "tot":
        return O.sum((0, 1))
    if kind == "lab":
        return O[idx].sum(0)
    if kind == "grp":
        return O[:, idx].sum(0).sum(0) if np.ndim(idx) else O[:, idx].sum(0)

def headline_rows(A, label, kind="tot", idx=None, nulls=NULLS):
    No = obs_counts(A, kind, idx)
    rows = []
    for nl in nulls:
        c = compare(No, null_reps(A, nl, kind, idx))
        for k in ("B", "Bcomp", "Bcyc"):
            rows.append({"set": label, "null": nl, "statistic": k, "observed": c[k]["obs"], "null_mean": c[k]["null_mean"],
                         "null_sd": c[k]["null_sd"], "z": c[k]["z"], "ratio": c[k]["ratio"], "P_emp": c[k]["P_emp"],
                         "n_sub_obs": c["nsub"], "n_sub_null": c["nsub_null"]})
    return rows

def per_family_z(A, nl):
    obs = A["fam_tot"]; reps = A[f"{nl}_famtot"]
    out = {"Bcomp": [], "Bcyc": [], "B": []}
    for f in range(obs.shape[0]):
        so = df.flux_stats(obs[f]); sn = [df.flux_stats(r) for r in reps[f]]
        for k in out:
            v = np.array([s[k] for s in sn]); sd = v.std(ddof=1)
            out[k].append((so[k] - v.mean()) / sd if sd > 0 else np.nan)
    return {k: np.array(v) for k, v in out.items()}

def tv_potentials(site, groups=None):
    """Pooled variant-tension potentials lambda_x = mean over columns of log kappa_i(x)."""
    tot, n = np.zeros(20), 0
    for s in site:
        lk = s["logk"].astype(float)
        if groups is not None:
            lk = lk[np.isin(s["grp"], groups)]
        tot += lk.sum(0); n += lk.shape[0]
    return tot / max(n, 1), n


def _decomp(J, M):
    iu = np.triu_indices(20, 1); ok = M[iu] > 0
    B = float(np.sum(J[iu][ok] ** 2 / M[iu][ok]))
    d = J.sum(1); Lap = np.diag(M.sum(1)) - M; phi = np.linalg.pinv(Lap) @ d
    Bcomp = float(d @ phi)
    return B, Bcomp, B - Bcomp


def corrected_stats(N_obs, N_null):
    """Bias-corrected statistics: the observed net flux minus the null's mean net flux,
    decomposed with the observed exchange totals M.  Calibrated by applying the same
    correction to each null replicate against the mean of the other replicates
    (leave-one-out), so the reference distribution is replicate noise alone."""
    so = df.flux_stats(N_obs); M = so["M"]
    Js = np.array([df.flux_stats(n)["J"] for n in N_null]); R = len(Js)
    Jbar = Js.mean(0)
    obs = _decomp(so["J"] - Jbar, M)
    ref = np.array([_decomp(Js[r] - (Js.sum(0) - Js[r]) / (R - 1), M) for r in range(R)])
    out = {}
    for k, name in enumerate(("B", "Bcomp", "Bcyc")):
        v = ref[:, k]
        out[name] = {"obs": obs[k], "ref_mean": float(v.mean()), "ref_sd": float(v.std(ddof=1)),
                     "z": float((obs[k] - v.mean()) / v.std(ddof=1)), "ratio": float(obs[k] / v.mean())}
    return out
