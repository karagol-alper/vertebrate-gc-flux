"""Final pre-specified analyses on the pooled polarised counts."""
import os
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import dirflux as df
import analysis as an
import results_tables as rt
import projections as pj

AA = list(df.AA)
LIN = {0: "stem and backbone", 1: "mammals", 2: "birds", 3: "turtles, crocodile", 4: "squamates", 5: "amphibians", 6: "teleosts"}


def headline(A_by_null, sets):
    """A_by_null: dict null label -> (aggregate A, null code inside A). sets: dict name -> label indices.
    Corrected statistics (observed minus null mean flux, leave-one-out noise) and raw ratios."""
    rows = []
    for nm, idx in sets.items():
        for lab, (A, code) in A_by_null.items():
            if A[f"{code}_lab"].shape[0] < 3:
                continue
            No = rt.counts_lab(A, idx); Nn = rt.nulls_lab(A, code, idx)
            c = an.corrected_stats(No, Nn); r = an.compare(No, Nn)
            for k in ("Bcomp", "Bcyc"):
                rows.append({"branches": nm, "null": lab, "statistic": k, "corrected": c[k]["obs"],
                             "noise_mean": c[k]["ref_mean"], "noise_sd": c[k]["ref_sd"], "z_corrected": c[k]["z"],
                             "x_noise": c[k]["ratio"], "raw_observed": r[k]["obs"], "raw_null_mean": r[k]["null_mean"],
                             "raw_ratio": r[k]["ratio"], "raw_z": r[k]["z"], "n_sub_obs": r["nsub"], "n_sub_null": r["nsub_null"]})
    return pd.DataFrame(rows)


def residue_gains(A, code, idx, label):
    """Per residue: net gain per 1,000 exchanges observed, null mean (scaled to observed exchanges), z."""
    No = rt.counts_lab(A, idx); Nn = rt.nulls_lab(A, code, idx)
    so = df.flux_stats(No); sn = [df.flux_stats(n) for n in Nn]
    k = so["M"].sum() / np.mean([s["M"].sum() for s in sn])
    g_obs = -so["d"]; g_null = -np.array([s["d"] for s in sn]) * k
    ex = so["M"].sum(1)
    return pd.DataFrame({"set": label, "aa": AA, "gain_obs_per_1k": 1000 * g_obs / ex,
                         "gain_null_per_1k": 1000 * g_null.mean(0) / ex,
                         "gain_corrected_per_1k": 1000 * (g_obs - g_null.mean(0)) / ex,
                         "z": (g_obs - g_null.mean(0)) / g_null.std(0, ddof=1), "exchanges": ex})


def correlate(res, props, value="gain_corrected_per_1k", cols=("codon_GC12", "codon_GC_all", "KD_hydropathy",
              "cost_AkashiGojobori2002", "Trifonov2004_rank")):
    p = props.set_index("aa").loc[AA] if "aa" in props.columns else props.loc[AA]
    out = []
    for c in cols:
        rho, P = spearmanr(res[value].values, p[c].values)
        out.append({"set": res["set"].iloc[0], "predictor": c, "spearman_rho": rho, "P": P})
    return pd.DataFrame(out)


def gc_index_by_set(A, code, idx, v):
    No = rt.counts_lab(A, idx); Nn = rt.nulls_lab(A, code, idx)
    io = float(pj.proj_index(No, v)); ir = pj.proj_index(Nn, v)
    return {"I_obs": io, "I_null_mean": float(ir.mean()), "I_null_sd": float(ir.std(ddof=1)),
            "dI": io - float(ir.mean()), "z": (io - float(ir.mean())) / float(ir.std(ddof=1)), "n_sub": float(pj.nsub(No))}


def lineage_table(count_dir, fams, null_code, v, gc_human, gc_lineage, nperm=5000):
    sets = {f"{LIN[L]}|{'terminal' if t else 'internal'}": [2 * L + t] for L in range(7) for t in (0, 1)}
    found, names, O, Nn = pj.load_sets(count_dir, fams, sets, null=null_code)
    rows = []
    for s, nm in enumerate(names):
        L = nm.split("|")[0]
        pooled = pj.pooled_index(O[:, s], Nn[:, s], v)
        r_h = pj.dose_response(O[:, s], Nn[:, s], v, gc_human.reindex(found).values, nperm=nperm)
        r_l = pj.dose_response(O[:, s], Nn[:, s], v, gc_lineage[L].reindex(found).values, nperm=nperm)
        rows.append({"lineage": L, "branches": nm.split("|")[1], "n_sub": pooled["n_sub"], "dI_pooled": pooled["dI"],
                     "z_pooled": pooled["z"], "rho_humanGC": r_h["spearman_rho"], "P_rho_humanGC": r_h["P_spearman"],
                     "slope_humanGC_per10pct": 10 * r_h["slope"], "z_slope_humanGC": r_h["z_slope_vs_null"],
                     "P_perm_humanGC": r_h["P_perm"], "rho_lineageGC": r_l["spearman_rho"], "P_rho_lineageGC": r_l["P_spearman"],
                     "slope_lineageGC_per10pct": 10 * r_l["slope"], "z_slope_lineageGC": r_l["z_slope_vs_null"],
                     "P_perm_lineageGC": r_l["P_perm"],
                     "dI_Q1_humanGC": r_h["per_bin"][0]["dI"], "dI_Q4_humanGC": r_h["per_bin"][3]["dI"],
                     "z_Q1_humanGC": r_h["per_bin"][0]["z"], "z_Q4_humanGC": r_h["per_bin"][3]["z"]})
    return pd.DataFrame(rows), (found, names, O, Nn)


def strata_table(A, code, props):
    """Corrected composition and cyclic statistics and GC12 / hydropathy shifts per column stratum,
    all branches pooled (null replicates are stored per stratum summed over branch labels)."""
    tm = {0: "soluble", 1: "transmembrane", 2: "unmapped"}; ent = {0: "H<=0.5", 1: "0.5<H<=1.5", 2: "H>1.5"}
    p = props.loc[AA]
    groups = {f"{tm[g // 3]}|{ent[g % 3]}": [g] for g in range(9)}
    groups.update({"soluble|all": [0, 1, 2], "transmembrane|all": [3, 4, 5], "unmapped|all": [6, 7, 8]})
    rows = []
    for nm, gs in groups.items():
        No = A["obs_lab_grp"][:, gs].sum((0, 1)); Nn = A[f"{code}_grp"][:, gs].sum(1)
        if pj.nsub(No) <= 0:
            continue
        c = an.corrected_stats(No, Nn)
        row = {"stratum": nm, "n_sub": float(pj.nsub(No)),
               "Bcomp_corrected_per_1k_sub": 1000 * c["Bcomp"]["obs"] / float(pj.nsub(No)), "Bcomp_z": c["Bcomp"]["z"],
               "Bcyc_corrected_per_1k_sub": 1000 * c["Bcyc"]["obs"] / float(pj.nsub(No)), "Bcyc_z": c["Bcyc"]["z"]}
        for key, col in (("GC12", "codon_GC12"), ("KD", "KD_hydropathy")):
            v = p[col].values; io = float(pj.proj_index(No, v)); ir = pj.proj_index(Nn, v)
            row[f"d{key}"] = io - float(ir.mean()); row[f"z_{key}"] = (io - float(ir.mean())) / float(ir.std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)
