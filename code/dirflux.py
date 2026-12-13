
"""
dirflux -- polarised amino-acid substitution counts on a rooted tree, their exact
Hodge (gradient + cyclic) decomposition, parametric-bootstrap nulls R0/R1, and
column-composition statistics (entropy, variant tension Tv).

Re-implementation of the framework of Karagol & Karagol (Eqs. 5-13) for
cross-family use.  Pure numpy/scipy.
"""
import re
import numpy as np
from scipy.special import gammainc
from scipy.stats import gamma as _gamma
from scipy.linalg import expm

AA = "ARNDCQEGHILKMFPSTWYV"
AA_IDX = {a: i for i, a in enumerate(AA)}


# ----------------------------------------------------------------- models
def read_paml_dat(path):
    """Exchangeabilities S (20x20, symmetric, zero diagonal) and frequencies pi
    from a PAML .dat file (lower triangle of 190 numbers, then 20 freqs)."""
    nums = []
    for line in open(path):
        line = line.split("//")[0]
        for tok in line.split():
            try:
                nums.append(float(tok))
            except ValueError:
                pass
        if len(nums) >= 210:
            break
    S = np.zeros((20, 20))
    k = 0
    for i in range(1, 20):
        for j in range(i):
            S[i, j] = S[j, i] = nums[k]
            k += 1
    pi = np.array(nums[190:210], float)
    return S, pi / pi.sum()


def make_Q(S, pi):
    Q = S * pi[None, :]
    np.fill_diagonal(Q, 0.0)
    np.fill_diagonal(Q, -Q.sum(1))
    return Q / (-np.sum(pi * np.diag(Q)))


class RevModel:
    """Reversible model q_xy = s_xy pi_y, scaled to one substitution per unit time."""
    def __init__(self, S, pi):
        self.S = S
        self.pi = np.asarray(pi, float) / np.sum(pi)
        self.Q = make_Q(S, self.pi)
        d = np.sqrt(self.pi)
        A = d[:, None] * self.Q / d[None, :]
        A = 0.5 * (A + A.T)
        lam, V = np.linalg.eigh(A)
        self.lam = lam
        self.U = V / d[:, None]
        self.Uinv = (V * d[:, None]).T

    def P(self, t):
        t = np.asarray(t, float)
        E = np.exp(np.multiply.outer(t, self.lam))
        P = np.einsum("ij,...j,jk->...ik", self.U, E, self.Uinv)
        P = np.clip(P, 0.0, None)
        return P / P.sum(-1, keepdims=True)


class GenModel:
    """General (possibly non-reversible) generator, transition matrices by expm."""
    def __init__(self, Q, pi):
        self.Q = np.asarray(Q, float)
        self.pi = np.asarray(pi, float)

    def P(self, t):
        t = np.asarray(t, float)
        out = np.empty(t.shape + (20, 20))
        for idx in np.ndindex(t.shape):
            out[idx] = expm(self.Q * t[idx])
        out = np.clip(out, 0.0, None)
        return out / out.sum(-1, keepdims=True)


def gamma_rates(alpha, K=4):
    """Mean rates of K discrete-gamma categories (Yang 1994), equal weights."""
    if K == 1:
        return np.ones(1), np.ones(1)
    q = _gamma.ppf(np.arange(1, K) / K, a=alpha, scale=1.0 / alpha)
    b = np.concatenate([[0.0], q, [np.inf]])
    r = K * np.diff(gammainc(alpha + 1.0, b * alpha))
    return r, np.full(K, 1.0 / K)


def empirical_pi(X, floor=1e-4):
    """Residue frequencies of an integer alignment (-1 = missing); absent residues
    get `floor` before renormalisation."""
    v = X[X >= 0]
    c = np.bincount(v, minlength=20).astype(float)
    f = c / c.sum()
    f[f == 0] = floor
    return f / f.sum()


# ------------------------------------------------------------------ trees
def parse_newick(s):
    """Return (names, children, blen) for a Newick string; node 0 is the top node."""
    s = s.strip().rstrip(";").strip()
    names, children, blen = [], [], []
    i = 0

    def new():
        names.append(None); children.append([]); blen.append(0.0)
        return len(names) - 1

    def parse_label(i):
        j = i
        while j < len(s) and s[j] not in ",():;":
            j += 1
        lab = s[i:j].strip()
        name, bl = lab, None
        if ":" in s[j:j+1]:
            k = j + 1
            while k < len(s) and s[k] not in ",();":
                k += 1
            bl = float(s[j+1:k])
            j = k
        return name, bl, j

    def node(i):
        me = new()
        if s[i] == "(":
            i += 1
            while True:
                c, i = node(i)
                children[me].append(c)
                if s[i] == ",":
                    i += 1
                    continue
                if s[i] == ")":
                    i += 1
                    break
        name, bl, i = parse_label(i)
        names[me] = name if name else None
        blen[me] = bl if bl is not None else 0.0
        return me, i

    root, _ = node(0)
    return names, children, blen


class Tree:
    """Rooted tree built from an (unrooted) Newick by rooting at a chosen node.
    Nodes are re-indexed; tips carry names."""
    def __init__(self, newick, outgroup=None, root_name=None):
        names, children, blen = parse_newick(newick)
        n = len(names)
        adj = [dict() for _ in range(n)]
        for u in range(n):
            for v in children[u]:
                adj[u][v] = blen[v]
                adj[v][u] = blen[v]
        tips = [u for u in range(n) if len(adj[u]) == 1]
        name2id = {names[u]: u for u in tips}
        if outgroup is not None:
            og = name2id[outgroup]
            root = next(iter(adj[og]))
        else:
            root = 0
        # orient from root
        order, parent = [root], {root: -1}
        k = 0
        while k < len(order):
            u = order[k]; k += 1
            for v in adj[u]:
                if v not in parent:
                    parent[v] = u
                    order.append(v)
        # suppress degree-2 nodes other than root
        self._build(order, parent, adj, names)
        self.outgroup = outgroup
        self.og_node = self.tip_index[outgroup] if outgroup is not None else None

    def _build(self, order, parent, adj, names):
        old2new = {u: i for i, u in enumerate(order)}
        n = len(order)
        self.parent = np.full(n, -1)
        self.blen = np.zeros(n)
        self.children = [[] for _ in range(n)]
        self.name = [None] * n
        for u in order:
            i = old2new[u]
            p = parent[u]
            if p >= 0:
                self.parent[i] = old2new[p]
                self.blen[i] = adj[u][p]
                self.children[old2new[p]].append(i)
            if len(adj[u]) == 1:
                self.name[i] = names[u]
        self.n = n
        self.root = 0
        self.preorder = list(range(n))           # BFS order is a valid preorder
        self.postorder = self.preorder[::-1]
        self.is_tip = np.array([len(c) == 0 for c in self.children])
        self.tips = [i for i in range(n) if self.is_tip[i]]
        self.tip_index = {self.name[i]: i for i in self.tips}

    def descendants_tips(self, v):
        out, stack = [], [v]
        while stack:
            u = stack.pop()
            if self.is_tip[u]:
                out.append(self.name[u])
            else:
                stack.extend(self.children[u])
        return out


def label_branches(tree, clades, default=0):
    """clades: list of (label_int, set_of_tip_names), from broad to narrow.  A
    branch (identified by its child node) gets the label of the last clade whose
    tip set contains all tips below the branch."""
    lab = np.full(tree.n, default)
    for v in range(tree.n):
        if v == tree.root:
            continue
        below = set(tree.descendants_tips(v))
        for L, S in clades:
            if below <= S:
                lab[v] = L
    return lab


# ------------------------------------------------- polarised expected counts
def encode(seqs, order):
    """seqs: dict name -> aligned string; order: names.  Returns int array (n, L)."""
    L = len(next(iter(seqs.values())))
    X = np.full((len(order), L), -1, dtype=np.int8)
    for r, nm in enumerate(order):
        s = seqs[nm]
        X[r] = [AA_IDX.get(ch, -1) for ch in s]
    return X


def reconstruct(tree, X, rows, model, rates, weights, branch_label=None, n_labels=1,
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
        Lt = np.zeros((C, 20))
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
                Msg[v] = np.einsum("cy,kxy->kcx", tipL[v], Pm[v])
            continue
        acc = np.ones((K, C, 20))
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
            Msg[v] = np.einsum("kcy,kxy->kcx", acc, Pm[v])
    root = tree.root
    lik = np.einsum("k,x,kcx->c", w, pi, Lp[root])
    logP = np.log(lik) + sL[root]
    ntot = nres[root]
    N = np.zeros((n_labels, n_groups, 20, 20))
    Nb = np.zeros((tree.n, 20, 20)) if per_branch else None
    site = np.zeros(C) if want_site else None
    # preorder (outside) pass
    A = {root: np.broadcast_to(pi, (K, C, 20))}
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
            Lv = np.broadcast_to(Lv, (K, C, 20))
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
                A[v] = np.einsum("kcx,kxy->kcy", B, Pm[v])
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


# ------------------------------------------------------------ simulation
def simulate(tree, model, rates, weights, C, rng, root_post=None, gap_rows=None,
             rows=None, X_obs=None):
    """Simulate an alignment of C columns down the rooted tree.
    root_post None: root residue ~ pi, rate category ~ weights (null R0).
    root_post (K, C, 20): (category, residue) at the root drawn from it (null R1).
    The observed gap pattern X_obs < 0 is copied onto the tips."""
    K = len(rates)
    if root_post is None:
        cats = rng.choice(K, size=C, p=np.asarray(weights) / np.sum(weights))
        cum = np.cumsum(model.pi)
        st = np.minimum(np.searchsorted(cum, rng.random(C) * cum[-1]), 19)
    else:
        flat = root_post.transpose(1, 0, 2).reshape(C, K * 20)
        cum = np.cumsum(flat, axis=1)
        u = rng.random(C)[:, None] * cum[:, -1:]
        idx = np.minimum((u > cum).sum(1), K * 20 - 1)
        cats, st = idx // 20, idx % 20
    states = {tree.root: st}
    cols = np.arange(C)
    for u in tree.preorder:
        for v in tree.children[u]:
            P = model.P(np.asarray(rates) * tree.blen[v])     # (K,20,20)
            rowsP = P[cats, states[u], :]                    # (C,20)
            cum = np.cumsum(rowsP, axis=1)
            r = rng.random(C)[:, None] * cum[:, -1:]
            states[v] = np.minimum((r > cum).sum(1), 19)
    Xs = np.array(X_obs, copy=True)
    for v in tree.tips:
        r = rows[tree.name[v]]
        x = states[v].astype(np.int8)
        x[X_obs[r] < 0] = -1
        Xs[r] = x
    return Xs


# -------------------------------------------------- flux statistics (Eqs. 7-10)
def flux_stats(N):
    N = np.array(N, float)
    np.fill_diagonal(N, 0.0)
    M = N + N.T
    J = N - N.T
    iu = np.triu_indices(20, 1)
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


# ------------------------------------------- column-composition statistics
def column_stats(X, sigma=0.1):
    """Per-column residue frequencies f (C,20), log kappa (C,20) for variant
    tension (Eq. 12; log R_i(x->y) = logk[i,y] - logk[i,x]) and entropy H (bits)."""
    C = X.shape[1]
    cnt = np.zeros((C, 20))
    for r in range(X.shape[0]):
        x = X[r]
        ok = x >= 0
        np.add.at(cnt, (np.arange(C)[ok], x[ok]), 1.0)
    n = cnt.sum(1, keepdims=True)
    f = np.divide(cnt, n, out=np.zeros_like(cnt), where=n > 0)
    Kk = np.exp(-(f[:, :, None] - f[:, None, :]) ** 2 / (2 * sigma ** 2))
    logk = np.log(Kk.sum(2))
    with np.errstate(divide="ignore", invalid="ignore"):
        H = -np.nansum(np.where(f > 0, f * np.log2(f), 0.0), axis=1)
    return f, logk, H


# ------------------------------------- site-heterogeneous stationary null (R2)
def site_models(S, Pi):
    """Column-specific reversible models q^c_xy = s_xy pi^c_y, each normalised to one
    substitution per unit time at its own equilibrium.  Pi: (C,20) rows summing to 1.
    Returns eigen-factors U (C,20,20), lam (C,20), Uinv (C,20,20)."""
    C = Pi.shape[0]
    Q = S[None, :, :] * Pi[:, None, :]
    idx = np.arange(20)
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


def simulate_sitewise(tree, factors, Pi, col_rate, rng, rows, X_obs):
    """Every column evolves under its own stationary reversible model, starting from
    its own equilibrium Pi[c]; col_rate[c] scales branch lengths.  Gaps copied."""
    U, lam, Uinv = factors
    C = Pi.shape[0]
    cum = np.cumsum(Pi, axis=1)
    st = np.minimum((rng.random(C)[:, None] * cum[:, -1:] > cum).sum(1), 19)
    states = {tree.root: st}
    ar = np.arange(C)
    for u in tree.preorder:
        for v in tree.children[u]:
            E = np.exp(lam * (col_rate * tree.blen[v])[:, None])
            rowsP = np.einsum("cj,cj,cjk->ck", U[ar, states[u], :], E, Uinv)
            rowsP = np.clip(rowsP, 0.0, None)
            c2 = np.cumsum(rowsP, axis=1)
            r = rng.random(C)[:, None] * c2[:, -1:]
            states[v] = np.minimum((r > c2).sum(1), 19)
    Xs = np.array(X_obs, copy=True)
    for v in tree.tips:
        rr = rows[tree.name[v]]
        x = states[v].astype(np.int8)
        x[X_obs[rr] < 0] = -1
        Xs[rr] = x
    return Xs


def midpoint_newick(newick):
    """Newick string rooted (bifurcating top node) at the midpoint of the longest tip-to-tip path."""
    names, children, blen = parse_newick(newick)
    n = len(names)
    adj = [dict() for _ in range(n)]
    for u in range(n):
        for v in children[u]:
            adj[u][v] = blen[v]; adj[v][u] = blen[v]
    tips = [u for u in range(n) if len(adj[u]) == 1]
    def far(src):
        dist, prev, stack = {src: 0.0}, {src: -1}, [src]
        while stack:
            u = stack.pop()
            for v, L in adj[u].items():
                if v not in dist:
                    dist[v] = dist[u] + L; prev[v] = u; stack.append(v)
        t = max((x for x in tips), key=lambda x: dist[x])
        return t, dist, prev
    a, _, _ = far(tips[0])
    b, dist, prev = far(a)
    half = dist[b] / 2.0
    v = b
    while dist[prev[v]] > half:
        v = prev[v]
    u = prev[v]                              # midpoint on edge u-v, dist[u] <= half < dist[v]
    du, dv = half - dist[u], dist[v] - half
    def rec(x, p):
        kids = [y for y in adj[x] if y != p]
        lab = names[x] if not kids else ""
        if not kids:
            return lab
        return "(" + ",".join(f"{rec(y, x)}:{adj[x][y]:.10f}" for y in kids) + ")"
    return f"({rec(u, v)}:{du:.10f},{rec(v, u)}:{dv:.10f});"
