"""Map each family's per-branch counts onto the branches of the species tree and pool them."""
import os
import numpy as np
import dirflux as df

CLADE_NAMES = {
    "Sarcopterygii": 31, "Actinopterygii": 8, "Tetrapoda": 30, "Neopterygii": 7, "Amniota": 28, "Amphibia": 2,
    "Teleostei": 6, "Mammalia": 17, "Sauropsida": 11, "Theria": 16, "Archelosauria": 8, "Squamata": 3,
    "Eutheria": 15, "Archosauria": 6, "Testudines": 2, "Exafroplacentalia": 14, "Aves": 5, "Boreoeutheria": 13,
    "Euarchontoglires": 8, "Laurasiatheria": 5, "Primates": 4, "Glires": 4, "Anthropoidea": 3, "Rodentia": 3,
    "Catarrhini": 2, "Murinae": 2}
MARKER = {"Sarcopterygii": "lchalumnae", "Actinopterygii": "ecalabaricus", "Tetrapoda": "xtropicalis",
          "Neopterygii": "loculatus", "Amniota": "oanatinus", "Amphibia": "lleishanense", "Teleostei": "drerio",
          "Mammalia": "oanatinus", "Sauropsida": "acarolinensis", "Theria": "mdomestica", "Archelosauria": "cpbellii",
          "Squamata": "nnaja", "Eutheria": "lafricana", "Archosauria": "cporosus", "Testudines": "psinensis",
          "Exafroplacentalia": "dnovemcinctus", "Aves": "ggallus", "Boreoeutheria": "hsapiens",
          "Euarchontoglires": "mmusculus", "Laurasiatheria": "btaurus", "Primates": "mmurinus", "Glires": "ocuniculus",
          "Anthropoidea": "cjacchus", "Rodentia": "cporcellus", "Catarrhini": "mmulatta", "Murinae": "rnorvegicus"}


def species_branches(nwk, outgroup="cmilii"):
    T = df.Tree(nwk, outgroup=outgroup)
    out = []
    for v in T.preorder:
        if v == T.root or v == T.og_node:
            continue
        D = frozenset(T.descendants_tips(v))
        name = next(iter(D)) if len(D) == 1 else None
        if name is None:
            for nm, k in CLADE_NAMES.items():
                if len(D) == k and MARKER[nm] in D and (nm != "Mammalia" or "hsapiens" in D) and (nm != "Amniota" or "ggallus" in D):
                    name = nm + " stem"
                    break
        out.append({"node": v, "tips": D, "blen": float(T.blen[v]), "terminal": bool(T.is_tip[v]),
                    "name": name or f"clade of {len(D)}"})
    return T, out


def map_family(keys, present, full):
    """Index of the species-tree branch for each of a family's branches (descendant-set keys),
    or -1 where missing species merge several species-tree branches into one."""
    restricted = {}
    for j, b in enumerate(full):
        R = frozenset(b["tips"] & present)
        if R:
            restricted.setdefault(R, []).append(j)
    idx = []
    for k in keys:
        c = restricted.get(frozenset(str(k).split(",")), [])
        idx.append(c[0] if len(c) == 1 else -1)
    return np.array(idx)


def pool(count_dir, fams, full, R):
    """Per species-tree branch: observed counts summed over families, and per family
    the observed net gain d, null net gains and substitution totals, for projections."""
    nb = len(full)
    O = np.zeros((nb, 20, 20)); Dn = np.zeros((R, nb, 20)); Nn = np.zeros((R, nb))
    fam_obs_d = {}; fam_null_d = {}; fam_n = {}; fam_null_n = {}
    nfam = np.zeros(nb, int)
    for fid in fams:
        p = os.path.join(count_dir, fid + ".npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        present = set().union(*[set(str(k).split(",")) for k in z["br_keys"]])
        m = map_family(z["br_keys"], present, full)
        ok = m >= 0
        Nb = z["Nb_obs"].astype(float)
        J = Nb - np.transpose(Nb, (0, 2, 1))
        d_obs = J.sum(2); n_obs = Nb.sum((1, 2))
        np.add.at(O, m[ok], Nb[ok])
        np.add.at(nfam, m[ok], 1)
        for r in range(R):
            np.add.at(Dn[r], m[ok], z["Nb_R2_d"][r][ok])
            np.add.at(Nn[r], m[ok], z["Nb_R2_n"][r][ok])
        fam_obs_d[fid] = (m[ok], d_obs[ok], n_obs[ok], z["Nb_R2_d"][:, ok].astype(float), z["Nb_R2_n"][:, ok].astype(float))
    return {"O": O, "Dn": Dn, "Nn": Nn, "nfam": nfam, "fam": fam_obs_d}


def branch_index(P, v, b):
    """GC-type projection on one species-tree branch b: observed index, null replicate indices."""
    O = P["O"][b]; n = O.sum()
    J = O - O.T; gain = -J.sum(1)
    io = float(gain @ v / n) if n > 0 else np.nan
    ir = np.array([(-P["Dn"][r, b]) @ v / P["Nn"][r, b] if P["Nn"][r, b] > 0 else np.nan for r in range(P["Dn"].shape[0])])
    return io, ir, n


def family_branch_index(P, v, b):
    """Per family: corrected index on branch b (obs minus null mean), and substitution total."""
    out = {}
    for fid, (m, d_obs, n_obs, d_null, n_null) in P["fam"].items():
        k = np.flatnonzero(m == b)
        if k.size == 0 or n_obs[k[0]] <= 0:
            continue
        k = k[0]
        io = float(-d_obs[k] @ v / n_obs[k])
        inull = np.array([(-d_null[r, k]) @ v / n_null[r, k] if n_null[r, k] > 0 else np.nan for r in range(d_null.shape[0])])
        out[fid] = (io - np.nanmean(inull), n_obs[k], inull)
    return out


def _pooled_subset(P, v, b, fids):
    so, sn, nn = 0.0, None, None
    no = 0.0
    for f in fids:
        m, d_obs, n_obs, d_null, n_null = P["fam"][f]
        k = np.flatnonzero(m == b)
        if k.size == 0:
            continue
        k = k[0]
        so += float(-d_obs[k] @ v); no += float(n_obs[k])
        g = -(d_null[:, k] @ v)
        sn = g if sn is None else sn + g
        nn = n_null[:, k].copy() if nn is None else nn + n_null[:, k]
    if no <= 0 or sn is None:
        return np.nan, np.nan
    ir = sn / nn
    return so / no - float(ir.mean()), (so / no - float(ir.mean())) / float(ir.std(ddof=1))


def branch_table(P, full, v, gcmat, nmin=50):
    from scipy.stats import spearmanr
    import pandas as pd
    rows = []
    hq = gcmat["hsapiens"].quantile([0.25, 0.75]).values
    for b, br in enumerate(full):
        if P["nfam"][b] < nmin:
            continue
        io, ir, n = branch_index(P, v, b)
        fb = family_branch_index(P, v, b)
        fids = [f for f in fb if f in gcmat.index]
        dI = np.array([fb[f][0] for f in fids])
        desc = [s for s in br["tips"] if s in gcmat.columns]
        gcd = gcmat.loc[fids, desc].mean(axis=1).values
        gch = gcmat.loc[fids, "hsapiens"].values
        ok = np.isfinite(dI)
        rh = spearmanr(dI[ok], gch[ok]); rd = spearmanr(dI[ok & np.isfinite(gcd)], gcd[ok & np.isfinite(gcd)])
        lo = [f for f, g in zip(fids, gch) if g <= hq[0]]; hi = [f for f, g in zip(fids, gch) if g >= hq[1]]
        dlo, zlo = _pooled_subset(P, v, b, lo); dhi, zhi = _pooled_subset(P, v, b, hi)
        rows.append({"branch": br["name"], "terminal": br["terminal"], "n_tips": len(br["tips"]), "blen": br["blen"],
                     "n_fam": int(P["nfam"][b]), "n_sub": n, "dI": io - np.nanmean(ir),
                     "z": (io - np.nanmean(ir)) / np.nanstd(ir, ddof=1),
                     "rho_humanGC": rh.correlation, "P_humanGC": rh.pvalue, "rho_descGC": rd.correlation, "P_descGC": rd.pvalue,
                     "dI_humanGC_Q1": dlo, "z_Q1": zlo, "dI_humanGC_Q4": dhi, "z_Q4": zhi, "node": br["node"]})
    return pd.DataFrame(rows)
