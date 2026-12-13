"""Codon alignments for the 150-family subset.
Re-runs the exact PREQUAL + MAFFT step for each family, checks that the kept columns
reproduce the stored alignment, then threads each verified CDS onto the kept columns.
Usage: python codon_prep.py WORKER N_WORKERS"""
import os, sys, json, re, time, shutil, itertools
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as pl

CACHE = os.path.join(os.environ["CS_WORKDIR"], ".cache"); BM = os.path.join(CACHE, "biomart")
OUT = os.path.join(CACHE, "cds", "aln"); os.makedirs(OUT, exist_ok=True)
BASES = "TCAG"; CODE = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
TRANS = {"".join(c): a for c, a in zip(itertools.product(BASES, repeat=3), CODE)}

def translate(cds):
    return "".join(TRANS.get(cds[i:i + 3], "X") for i in range(0, len(cds) - len(cds) % 3, 3))

def main(w, nw):
    sub = json.load(open(os.path.join(CACHE, "cds", "subset150.json")))[w::nw]
    SPECIES = json.load(open(os.path.join(BM, "species.json"))); allsp = [s for v in SPECIES.values() for s in v]
    pep = pl.load_peptides(BM, allsp); orth = pl.load_orthologs(BM, allsp)
    tp = {}
    for sp in allsp:
        d = pd.read_csv(os.path.join(BM, f"tpep_{sp}.tsv"), sep="\t", dtype=str).dropna(subset=["peptide"])
        tp[sp] = dict(zip(d["peptide"].str.strip(), d["ensembl_peptide_id"]))
    cds = {}
    for sp in allsp:
        p = os.path.join(CACHE, "cds", f"cds_{sp}.tsv")
        if os.path.exists(p):
            d = pd.read_csv(p, sep="\t", dtype=str).dropna()
            cds[sp] = dict(zip(d["ensembl_peptide_id"], d["coding"].str.upper()))
    BIN = pl.env_bin()
    for fid in sub:
        if os.path.exists(os.path.join(OUT, f"{fid}.json")):
            continue
        t0 = time.time()
        seqs, why = pl.assemble(fid, allsp, orth, pep)
        tmp = os.path.join(CACHE, "cds", "tmp", fid); os.makedirs(tmp, exist_ok=True)
        kept, hpos, st = pl.align_family(fid, seqs, tmp, BIN)
        orig = pl.read_fasta(os.path.join(CACHE, "aln", f"{fid}.fa.orig"))
        final = pl.read_fasta(os.path.join(CACHE, "aln", f"{fid}.fa"))
        same = all(kept.get(n) == orig[n] for n in orig) and set(kept) == set(orig)
        full = pl.read_fasta(os.path.join(tmp, f"{fid}.aln.fa"))
        filt = pl.read_fasta(os.path.join(tmp, f"{fid}.raw.fa.filtered"))
        names = list(full)
        Mfull = np.array([list(full[n].upper()) for n in names])
        h = Mfull[names.index("hsapiens")]
        resid = (Mfull != "-") & (Mfull != "X")
        keep = (h != "-") & (h != "X") & (resid.mean(0) >= 0.7)
        kcols = np.flatnonzero(keep)
        rep = {"fid": fid, "reproduced": bool(same), "n_cols": int(keep.sum()), "species": {}}
        codon_rows = {}
        for n in final:                                   # species kept after coverage cleanup
            row = Mfull[names.index(n)]
            ridx = np.cumsum(row != "-") - 1               # residue index at each column
            raw = seqs[n]
            pid = tp[n].get(pep[n][orth[n][fid]].strip() if n != "hsapiens" else pep[n][fid].strip())
            cs = cds.get(n, {}).get(pid) if pid else None
            status = "no cds"
            cod = ["---"] * len(kcols)
            if cs is not None:
                tr = translate(cs).rstrip("*") if len(cs) % 3 == 0 else None
                fseq = filt[n].replace("-", "") if n in filt else ""
                off = None
                for o in range(0, len(raw) - len(fseq) + 1):
                    if all(c == "X" or c == raw[o + j] for j, c in enumerate(fseq)):
                        off = o
                        break
                if tr is None:
                    status = "cds length not a multiple of 3"
                elif off is None:
                    status = "masking removed internal residues"
                elif len(tr) != len(raw) or not all(a == b or b == "X" for a, b in zip(tr, raw)):
                    status = "translation mismatch"
                else:
                    status = "ok"
                    for k, c in enumerate(kcols):
                        a = row[c]
                        if a in ("-", "X"):
                            continue
                        i = ridx[c] + off
                        codon = cs[3 * i:3 * i + 3]
                        if TRANS.get(codon) == a:
                            cod[k] = codon
            rep["species"][n] = status
            codon_rows[n] = "".join(cod)
        pl.write_fasta(codon_rows, os.path.join(OUT, f"{fid}.codon.fa"))
        rep["seconds"] = round(time.time() - t0, 1)
        json.dump(rep, open(os.path.join(OUT, f"{fid}.json"), "w"))
        shutil.rmtree(tmp, ignore_errors=True)
        print(fid, "reproduced" if same else "NOT reproduced", sum(v == "ok" for v in rep["species"].values()), "/", len(final), rep["seconds"], "s", flush=True)

if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
