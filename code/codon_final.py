"""Codon-level dissection of the amino-acid flux for the CDS subset.

1. Synonymous GC3 and non-synonymous GC12 shifts per substitution, observed vs the
   site-heterogeneous codon null (R2c), internal and terminal branches.
2. Corrected compositional and cyclic statistics at 61 codon states, and after lumping the
   same codon counts to 20 amino acids.
3. Lumping decomposition: the corrected codon flux is split into its gradient and cyclic parts
   at the codon level, each part is lumped to amino acids, and the amino-acid cyclic flux is
   attributed to the two sources.
4. Per-family coupling of synonymous GC3 shifts with amino-acid GC12 shifts."""
import os
import numpy as np
import pandas as pd
from scipy import stats
import codonflux as cf
import codon_analysis as ca


def lump_flux(J61):
    """Sum an antisymmetric 61x61 flux into 20x20 amino-acid flux (synonymous pairs drop out)."""
    J20 = cf.LUMP.T @ J61 @ cf.LUMP
    np.fill_diagonal(J20, 0.0)
    return J20


def grad_cyc(J, M):
    """Gradient and cyclic parts of flux J under exchange weights M."""
    d = J.sum(1); Lap = np.diag(M.sum(1)) - M; phi = np.linalg.pinv(Lap) @ d
    G = M * (phi[:, None] - phi[None, :])
    return G, J - G


def wnorm(A, B, M):
    """Weighted inner product sum_{x<y} A_xy B_xy / M_xy."""
    iu = np.triu_indices(M.shape[0], 1); ok = M[iu] > 0
    return float(np.sum(A[iu][ok] * B[iu][ok] / M[iu][ok]))


def lumping_decomposition(N_obs, N_null):
    """Attribute the corrected amino-acid cyclic flux to lumped codon gradient and codon cyclic flux."""
    N = N_obs.copy(); np.fill_diagonal(N, 0.0)
    Nn = [x.copy() for x in N_null]
    for x in Nn:
        np.fill_diagonal(x, 0.0)
    k = N.sum() / np.mean([x.sum() for x in Nn])
    J61 = (N - N.T) - k * np.mean([x - x.T for x in Nn], axis=0)
    M61 = N + N.T
    G61, C61 = grad_cyc(J61, M61)
    M20 = cf.LUMP.T @ M61 @ cf.LUMP; np.fill_diagonal(M20, 0.0)
    LG, LC = lump_flux(G61), lump_flux(C61)
    _, cycLG = grad_cyc(LG, M20); _, cycLC = grad_cyc(LC, M20)
    tot = cycLG + cycLC
    out = {"Bcyc_aa_total": wnorm(tot, tot, M20), "from_codon_gradient": wnorm(cycLG, cycLG, M20),
           "from_codon_cycles": wnorm(cycLC, cycLC, M20), "cross_term": 2 * wnorm(cycLG, cycLC, M20),
           "Bcomp_codon": wnorm(G61, G61, M61), "Bcyc_codon": wnorm(C61, C61, M61)}
    out["share_from_codon_gradient"] = wnorm(cycLG, tot, M20) / out["Bcyc_aa_total"]
    out["share_from_codon_cycles"] = wnorm(cycLC, tot, M20) / out["Bcyc_aa_total"]
    return out


def family_shift(No, Rc, v, mask):
    io, _ = ca.gc_index(No, v, mask)
    ir = np.array([ca.gc_index(x, v, mask)[0] for x in Rc])
    return io - np.nanmean(ir)


def run(count_dir, fams, aa_count_dir, gc12_aa, gc_human):
    O, R, per, meta = ca.load(count_dir, fams)
    fams_done = [m["fid"] for m in meta]
    sets = {"internal": (O[0::2].sum(0), R[:, 0]), "terminal": (O[1::2].sum(0), R[:, 1])}
    rows_gc, rows_flux, rows_lump = [], [], []
    for nm, (Os, Rs) in sets.items():
        for k, v in ca.gc_table(Os, Rs).items():
            rows_gc.append({"branches": nm, "statistic": k, **v})
        c61 = ca.corrected(Os, Rs)
        c20 = ca.corrected(cf.lump(Os), np.array([cf.lump(x) for x in Rs]))
        for lev, c in (("codon (61 states)", c61), ("lumped to amino acids", c20)):
            rows_flux.append({"branches": nm, "level": lev, "n_sub_obs": c["n_obs"], "n_sub_null": c["n_null"],
                              "Bcomp": c["Bcomp"], "Bcomp_noise": c["Bcomp_noise"], "Bcomp_x": c["Bcomp_x"],
                              "Bcyc": c["Bcyc"], "Bcyc_noise": c["Bcyc_noise"], "Bcyc_x": c["Bcyc_x"], "Bcyc_z": c["Bcyc_z"]})
        rows_lump.append({"branches": nm, **lumping_decomposition(Os, Rs)})
    # amino-acid level analysis of the same families, from the protein counts and their R2-split null
    A_O = np.zeros((14, 20, 20)); A_R = None
    for fid in fams_done:
        z = np.load(os.path.join(aa_count_dir, fid + ".npz"))
        A_O += z["N_obs"].astype(float).sum(1)
        A_R = z["R2_lab"].astype(float) if A_R is None else A_R + z["R2_lab"].astype(float)
    for nm, idx in (("internal", list(range(0, 14, 2))), ("terminal", list(range(1, 14, 2)))):
        c = ca.corrected(A_O[idx].sum(0), A_R[:, idx].sum(1), scale_null=False)
        rows_flux.append({"branches": nm, "level": "protein-level counts (R2-split)", "n_sub_obs": c["n_obs"], "n_sub_null": c["n_null"],
                          "Bcomp": c["Bcomp"], "Bcomp_noise": c["Bcomp_noise"], "Bcomp_x": c["Bcomp_x"],
                          "Bcyc": c["Bcyc"], "Bcyc_noise": c["Bcyc_noise"], "Bcyc_x": c["Bcyc_x"], "Bcyc_z": c["Bcyc_z"]})
    # per-family coupling on internal branches
    fam_rows = []
    for fid in fams_done:
        No, Rc = per[fid]
        Oi, Ri = No[0::2].sum(0), Rc[:, 0]
        z = np.load(os.path.join(aa_count_dir, fid + ".npz"))
        ao = z["N_obs"].astype(float).sum(1)[0::2].sum(0); ar = z["R2_lab"].astype(float)[:, 0::2].sum(1)
        def ix(N, v):
            N = N.copy(); np.fill_diagonal(N, 0.0); n = N.sum()
            return float((N * (v[None, :] - v[:, None])).sum() / n) if n > 0 else np.nan
        aa_shift = ix(ao, gc12_aa) - np.nanmean([ix(x, gc12_aa) for x in ar])
        fam_rows.append({"fid": fid, "syn_GC3_shift": family_shift(Oi, Ri, ca.GC3, ca.SYN),
                         "nonsyn_GC12_shift": family_shift(Oi, Ri, ca.GC12, ca.NONSYN),
                         "aa_GC12_shift_R2split": aa_shift, "human_gene_GC": gc_human.get(fid, np.nan)})
    fam = pd.DataFrame(fam_rows)
    return (pd.DataFrame(rows_gc), pd.DataFrame(rows_flux), pd.DataFrame(rows_lump), fam, pd.DataFrame(meta))


def partial_spearman(x, y, z):
    """Spearman correlation of x and y after removing the rank-linear effect of z from both."""
    rx, ry, rz = (stats.rankdata(a) for a in (x, y, z))
    def res(a, b):
        X = np.c_[np.ones_like(b), b]; return a - X @ np.linalg.lstsq(X, a, rcond=None)[0]
    return stats.pearsonr(res(rx, rz), res(ry, rz))
