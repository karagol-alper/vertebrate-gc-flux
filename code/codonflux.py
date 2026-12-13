"""codonflux -- 61-state (sense-codon) versions of the dirflux routines, generated from
dirflux by replacing the 20-state dimension with the model's state count, plus the
Goldman-Yang codon model and codon utilities."""
import itertools
import numpy as np
import dirflux as df

BASES = "TCAG"
_CODE = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
_ALL = ["".join(c) for c in itertools.product(BASES, repeat=3)]
CODONS = [c for c, a in zip(_ALL, _CODE) if a != "*"]
CODON_AA = np.array([df.AA_IDX[a] for c, a in zip(_ALL, _CODE) if a != "*"])
C_IDX = {c: i for i, c in enumerate(CODONS)}
NC = len(CODONS)
NT_IDX = {b: k for k, b in enumerate(BASES)}
CODON_NT = np.array([[NT_IDX[c[k]] for k in range(3)] for c in CODONS])
LUMP = np.zeros((NC, 20)); LUMP[np.arange(NC), CODON_AA] = 1.0


def gy_exchange(kappa, omega):
    """Goldman-Yang exchangeabilities: single-nucleotide changes only, kappa for
    transitions, omega for non-synonymous changes."""
    S = np.zeros((NC, NC))
    for i, c1 in enumerate(CODONS):
        for j, c2 in enumerate(CODONS):
            d = [k for k in range(3) if c1[k] != c2[k]]
            if i == j or len(d) != 1:
                continue
            k = d[0]
            s = kappa if (c1[k] in "AG") == (c2[k] in "AG") else 1.0
            if CODON_AA[i] != CODON_AA[j]:
                s *= omega
            S[i, j] = s
    return S


NEIGH = gy_exchange(1.0, 1.0) > 0


def f3x4(Xc):
    """F3x4 codon frequencies from position-specific nucleotide counts (sense codons, renormalised)."""
    v = Xc[Xc >= 0]
    cc = np.bincount(v, minlength=NC).astype(float)
    pf = np.zeros((3, 4))
    for k in range(3):
        pf[k] = np.bincount(CODON_NT[:, k], weights=cc, minlength=4)
    pf = pf / pf.sum(1, keepdims=True)
    pi = pf[0, CODON_NT[:, 0]] * pf[1, CODON_NT[:, 1]] * pf[2, CODON_NT[:, 2]]
    pi = np.maximum(pi, 1e-6)
    return pi / pi.sum()


def encode_codons(seqs, order):
    L = len(next(iter(seqs.values()))) // 3
    X = np.full((len(order), L), -1, dtype=np.int8)
    for r, nm in enumerate(order):
        s = seqs[nm]
        X[r] = [C_IDX.get(s[3 * k:3 * k + 3], -1) for k in range(L)]
    return X


def lump(N):
    """Codon-level counts (..., 61, 61) summed to amino-acid level (..., 20, 20)."""
    return np.einsum("xa,...xy,yb->...ab", LUMP, N, LUMP)


def reconstruct_k(tree, X, rows, model, rates, weights, branch_label=None, n_labels=1,
                col_group=None, n_groups=1, count_skip=(), want_root_post=False,
                want_site=False, per_branch=False):
    """Posterior expected numbers of branches carrying x->y (Eqs. 5-6).

    tree: Tree; X: (nseq, C) int alignment, -1 missing; rows: dict tip name -> row in X.
    rates, weights: rate categories.  branch_label[v] in [0, n_labels) labels branch
    parent(v)->v; col_group[c] in [0, n_groups) labels columns.  Branches whose child
    node is in count_skip contribute no counts (e.g. the outgroup branch).
    Returns dict with N (n_labels, n_groups, 20, 20), logL, site_changes (C,),
    and optionally root posterior (K, C, 20)."""
    K = len(rates)
    ns = len(model.pi)
    C = X.shape[1]
    w = np.asarray(weights, float)
    pi = model.pi
    if branch_label is None:
        branch_label = np.zeros(tree.n, int)
    if col_group is None:
        col_group = np.zeros(C, int)
    gidx = [np.flatnonzero(col_group == g) for g in range(n_groups)]
    Pm = {}
    for v in range(tree.n):
        if v != tree.root:
            Pm[v] = model.P(np.asarray(rates) * tree.blen[v])      # (K,20,20)
    # tips
    tipL, nres = {}, {}
    for v in tree.tips:
        x = X[rows[tree.name[v]]]
        Lt = np.zeros((C, ns))
        ok = x >= 0
        Lt[np.arange(C)[ok], x[ok]] = 1.0
        Lt[~ok] = 1.0
        tipL[v] = Lt
        nres[v] = ok.astype(np.int32)
    # postorder
    Lp, sL, Msg = {}, {}, {}
    for v in tree.postorder:
        if tree.is_tip[v]:
            sL[v] = np.zeros(C)
            if v != tree.root:
                Msg[v] = np.matmul(tipL[v][None], np.transpose(Pm[v], (0, 2, 1)))
            continue
        acc = np.ones((K, C, ns))
        s = np.zeros(C)
        nr = np.zeros(C, np.int32)
        for ch in tree.children[v]:
            acc *= Msg[ch]
            s += sL[ch]
            nr += nres[ch]
        m = acc.max(axis=(0, 2))
        m[m <= 0] = 1.0
        acc /= m[None, :, None]
        s += np.log(m)
        Lp[v], sL[v], nres[v] = acc, s, nr
        if v != tree.root:
            Msg[v] = np.matmul(acc, np.transpose(Pm[v], (0, 2, 1)))
    root = tree.root
    lik = np.einsum("k,x,kcx->c", w, pi, Lp[root])
    logP = np.log(lik) + sL[root]
    ntot = nres[root]
    N = np.zeros((n_labels, n_groups, ns, ns))
    Nb = np.zeros((tree.n, ns, ns)) if per_branch else None
    site = np.zeros(C) if want_site else None
    # preorder (outside) pass
    A = {root: np.broadcast_to(pi, (K, C, ns))}
    sA = {root: np.zeros(C)}
    skip = set(count_skip)
    for u in tree.preorder:
        if tree.is_tip[u]:
            continue
        chs = tree.children[u]
        for v in chs:
            B = np.array(A[u], copy=True)
            sB = sA[u].copy()
            for w2 in chs:
                if w2 != v:
                    B *= Msg[w2]
                    sB += sL[w2]
            m = B.max(axis=(0, 2))
            m[m <= 0] = 1.0
            B /= m[None, :, None]
            sB += np.log(m)
            Lv = tipL[v][None] if tree.is_tip[v] else Lp[v]
            Lv = np.broadcast_to(Lv, (K, C, ns))
            if v not in skip:
                mask = (nres[v] > 0) & ((ntot - nres[v]) > 0)
                cw = np.exp(sB + sL[v] - logP) * mask
                lab = branch_label[v]
                for g in range(n_groups):
                    idx = gidx[g]
                    if idx.size == 0:
                        continue
                    cwg = cw[idx]
                    if not cwg.any():
                        continue
                    for k in range(K):
                        Xk = B[k][idx] * (w[k] * cwg)[:, None]
                        Mk = (Xk.T @ Lv[k][idx]) * Pm[v][k]
                        N[lab, g] += Mk
                        if per_branch:
                            Nb[v] += Mk
                if want_site:
                    diag = np.einsum("k,kcx,kx,kcx->c", w, B, np.diagonal(Pm[v], axis1=1, axis2=2), Lv)
                    site += (1.0 - diag * np.exp(sB + sL[v] - logP)) * mask
            if not tree.is_tip[v]:
                A[v] = np.matmul(B, Pm[v])
                sA[v] = sB
    for a in range(n_labels):
        for g in range(n_groups):
            np.fill_diagonal(N[a, g], 0.0)
    out = {"N": N, "logL": float(logP.sum()), "logP": logP}
    if per_branch:
        for v in range(tree.n):
            np.fill_diagonal(Nb[v], 0.0)
        out["Nb"] = Nb
    if want_site:
        out["site_changes"] = site
    if want_root_post:
        post = w[:, None, None] * pi[None, None, :] * Lp[root]
        post /= post.sum(axis=(0, 2), keepdims=True)
        out["root_post"] = post
    return out


def site_models_k(S, Pi):
    """Column-specific reversible models q^c_xy = s_xy pi^c_y, each normalised to one
    substitution per unit time at its own equilibrium.  Pi: (C,20) rows summing to 1.
    Returns eigen-factors U (C,20,20), lam (C,20), Uinv (C,20,20)."""
    C = Pi.shape[0]
    Q = S[None, :, :] * Pi[:, None, :]
    idx = np.arange(Pi.shape[1])
    Q[:, idx, idx] = 0.0
    Q[:, idx, idx] = -Q.sum(2)
    rate = -np.einsum("cx,cxx->c", Pi, Q)
    Q /= rate[:, None, None]
    d = np.sqrt(Pi)
    A = d[:, :, None] * Q / d[:, None, :]
    A = 0.5 * (A + A.transpose(0, 2, 1))
    lam, V = np.linalg.eigh(A)
    U = V / d[:, :, None]
    Uinv = (V * d[:, :, None]).transpose(0, 2, 1)
    return U, lam, Uinv


def simulate_sitewise_k(tree, factors, Pi, col_rate, rng, rows, X_obs):
    """Every column evolves under its own stationary reversible model, starting from
    its own equilibrium Pi[c]; col_rate[c] scales branch lengths.  Gaps copied."""
    U, lam, Uinv = factors
    C = Pi.shape[0]
    cum = np.cumsum(Pi, axis=1)
    st = np.minimum((rng.random(C)[:, None] * cum[:, -1:] > cum).sum(1), Pi.shape[1] - 1)
    states = {tree.root: st}
    ar = np.arange(C)
    for u in tree.preorder:
        for v in tree.children[u]:
            E = np.exp(lam * (col_rate * tree.blen[v])[:, None])
            rowsP = np.einsum("cj,cj,cjk->ck", U[ar, states[u], :], E, Uinv)
            rowsP = np.clip(rowsP, 0.0, None)
            c2 = np.cumsum(rowsP, axis=1)
            r = rng.random(C)[:, None] * c2[:, -1:]
            states[v] = np.minimum((r > c2).sum(1), Pi.shape[1] - 1)
    Xs = np.array(X_obs, copy=True)
    for v in tree.tips:
        rr = rows[tree.name[v]]
        x = states[v].astype(np.int8)
        x[X_obs[rr] < 0] = -1
        Xs[rr] = x
    return Xs


def flux_stats_k(N):
    N = np.array(N, float)
    np.fill_diagonal(N, 0.0)
    M = N + N.T
    J = N - N.T
    iu = np.triu_indices(N.shape[0], 1)
    m, j = M[iu], J[iu]
    ok = m > 0
    B = float(np.sum(j[ok] ** 2 / m[ok]))
    d = J.sum(1)
    Lap = np.diag(M.sum(1)) - M
    Lp = np.linalg.pinv(Lap)
    phi = Lp @ d
    Bcomp = float(d @ phi)
    G = M * (phi[:, None] - phi[None, :])
    Cyc = J - G
    cm = Cyc[iu]
    Bcyc = float(np.sum(cm[ok] ** 2 / m[ok]))
    with np.errstate(invalid="ignore", divide="ignore"):
        A = np.where(M > 0, J / M, 0.0)
    return {"B": B, "Bcomp": Bcomp, "Bcyc": Bcyc, "d": d, "phi": phi - phi.mean(),
            "J": J, "M": M, "A": A, "Cyc": Cyc, "G": G, "nsub": float(N.sum())}

