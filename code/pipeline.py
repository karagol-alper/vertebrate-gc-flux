
"""Pipeline helpers: family assembly and QC, PREQUAL + MAFFT alignment, column
filtering, species-tree pruning, IQ-TREE output parsing."""
import os, re, json, subprocess, glob
import numpy as np, pandas as pd

def env_bin():
    # Directory holding prequal, mafft and iqtree2: $TOOLS_BIN, else the one on PATH,
    # else the conda environment used for the original run.
    import shutil
    if os.environ.get("TOOLS_BIN"):
        return os.environ["TOOLS_BIN"]
    if shutil.which("prequal"):
        return os.path.dirname(shutil.which("prequal"))
    c = sorted(glob.glob("/root/.claude-science/cc/*/compute.envs/gen/*/bin/prequal"), key=os.path.getmtime)
    return os.path.dirname(c[-1])

def load_peptides(BM, allsp):
    pep = {}
    for sp in allsp:
        d = pd.read_csv(os.path.join(BM, f"tpep_{sp}.tsv"), sep="\t", dtype=str).dropna(subset=["peptide"])
        d["L"] = d["peptide"].str.len()
        d = d.sort_values("L", ascending=False).drop_duplicates("ensembl_gene_id")
        pep[sp] = dict(zip(d["ensembl_gene_id"], d["peptide"]))
    return pep

def load_orthologs(BM, allsp):
    orth = {}
    for sp in allsp:
        if sp == "hsapiens": continue
        h = pd.read_csv(os.path.join(BM, f"homologs_{sp}.tsv"), sep="\t", dtype=str)
        h = h[h[f"{sp}_homolog_orthology_type"] == "ortholog_one2one"].drop_duplicates("ensembl_gene_id")
        orth[sp] = dict(zip(h["ensembl_gene_id"], h[f"{sp}_homolog_ensembl_gene"]))
    return orth

def clean(seq):
    s = seq.strip().rstrip("*")
    if "*" in s: return None
    return re.sub(r"[UOBZJ]", "X", s.upper())

def assemble(hgene, allsp, orth, pep, min_species=34, Lmin=100, Lmax=2000):
    hs = clean(pep["hsapiens"].get(hgene, "")) if hgene in pep["hsapiens"] else None
    if not hs or not (Lmin <= len(hs) <= Lmax): return None, "human length"
    seqs = {"hsapiens": hs}
    for sp in allsp:
        if sp == "hsapiens": continue
        g = orth[sp].get(hgene)
        if g is None or g not in pep[sp]: continue
        s = clean(pep[sp][g])
        if s is None: continue
        if not (0.5 * len(hs) <= len(s) <= 2.0 * len(hs)): continue
        if s.count("X") > 0.1 * len(s): continue
        seqs[sp] = s
    if "cmilii" not in seqs: return None, "no shark"
    if len(seqs) < min_species: return None, "too few species"
    return seqs, "ok"

def write_fasta(seqs, path):
    with open(path, "w") as f:
        for k, v in seqs.items():
            f.write(f">{k}\n{v}\n")

def read_fasta(path):
    seqs, name = {}, None
    for line in open(path):
        line = line.strip()
        if not line: continue
        if line.startswith(">"):
            name = line[1:].split()[0]; seqs[name] = []
        else:
            seqs[name].append(line)
    return {k: "".join(v) for k, v in seqs.items()}

def align_family(fid, seqs, wdir, BIN, occ=0.7):
    """PREQUAL masking of non-homologous residues, MAFFT FFT-NS-i, then keep columns
    with a human residue and >= occ occupancy. Returns kept alignment and the
    1-based human positions of kept columns."""
    raw = os.path.join(wdir, f"{fid}.raw.fa"); write_fasta(seqs, raw)
    subprocess.run([os.path.join(BIN, "prequal"), "-pptype", "closest", "3", raw], cwd=wdir, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    filt = raw + ".filtered"
    aln = os.path.join(wdir, f"{fid}.aln.fa")
    with open(aln, "w") as out:
        subprocess.run([os.path.join(BIN, "mafft"), "--retree", "2", "--maxiterate", "1000", "--quiet",
                        "--thread", "1", "--anysymbol", filt], stdout=out, check=True)
    A = read_fasta(aln)
    names = list(A)
    M = np.array([list(A[n].upper()) for n in names])
    h = M[names.index("hsapiens")]
    hpos = np.cumsum(h != "-")
    resid = (M != "-") & (M != "X")
    keep = (h != "-") & (h != "X") & (resid.mean(0) >= occ)
    kept = {n: "".join(M[i, keep]) for i, n in enumerate(names)}
    masked = int(sum(seqs[n].count("X") for n in seqs))
    masked_after = int(sum(open(filt).read().count("X") for _ in [0]))
    for p in (raw, raw + ".filtered.PP", raw + ".warning", raw + ".dsv"):
        pass
    return kept, hpos[keep].tolist(), {"cols_aligned": int(M.shape[1]), "cols_kept": int(keep.sum()),
                                       "X_before": masked, "X_after_prequal": masked_after}

def prune_newick(nwk, keep):
    """Topology-only Newick of the subtree spanning taxa in `keep`."""
    names, children, blen = parse(nwk)
    n = len(names)
    adj = {u: set() for u in range(n)}
    for u in range(n):
        for v in children[u]:
            adj[u].add(v); adj[v].add(u)
    tipname = {u: names[u] for u in range(n) if len(adj[u]) == 1}
    alive = set(range(n))
    changed = True
    while changed:
        changed = False
        for u in list(alive):
            if len(adj[u]) == 1 and (u not in tipname or tipname[u] not in keep):
                (v,) = adj[u]; adj[v].discard(u); adj[u].clear(); alive.discard(u); changed = True
    for u in list(alive):
        if len(adj[u]) == 2 and u not in tipname:
            a, b = adj[u]; adj[a].discard(u); adj[b].discard(u); adj[a].add(b); adj[b].add(a)
            adj[u].clear(); alive.discard(u)
    start = next(u for u in alive if len(adj[u]) >= 3)
    def rec(u, p):
        kids = [v for v in adj[u] if v != p]
        if not kids: return tipname[u]
        return "(" + ",".join(rec(v, u) for v in kids) + ")"
    return rec(start, -1) + ";"

def parse(s):
    import dirflux
    return dirflux.parse_newick(s)

def parse_iqtree(path):
    txt = open(path).read()
    out = {}
    m = re.search(r"Log-likelihood of the tree:\s*(-?[\d.]+)", txt);  out["logL"] = float(m.group(1)) if m else None
    m = re.search(r"Gamma shape alpha:\s*([\d.]+)", txt);            out["alpha"] = float(m.group(1)) if m else None
    m = re.search(r"Model of substitution:\s*(\S+)", txt);            out["model"] = m.group(1) if m else None
    m = re.search(r"Bayesian information criterion \(BIC\) score:\s*(-?[\d.]+)", txt); out["BIC"] = float(m.group(1)) if m else None
    cats = re.findall(r"^\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s*$", txt.split("Site proportion and rates:")[-1] if "Site proportion and rates" in txt else "", re.M)
    m = re.search(r"Site proportion and rates:\s*(.*)", txt)
    if m:
        pr = re.findall(r"\(([\d.]+),([\d.]+)\)", m.group(1))
        out["freerate_w"] = [float(a) for a, b in pr]; out["freerate_r"] = [float(b) for a, b in pr]
    fr = re.findall(r"pi\(([A-Z])\)\s*=\s*([\d.]+)", txt)
    if fr: out["pi"] = {a: float(v) for a, v in fr}
    return out
