
"""Assemble, QC and align families in random order until N_TARGET pass.
Usage: python align_driver.py N_TARGET"""
import os, sys, json, re, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as pl

CACHE = os.path.join(os.environ["CS_WORKDIR"], ".cache"); BM = os.path.join(CACHE, "biomart")
ALN = os.path.join(CACHE, "aln"); TMP = os.path.join(CACHE, "aln_tmp")
os.makedirs(ALN, exist_ok=True); os.makedirs(TMP, exist_ok=True)

def tm_intervals(txt):
    if not isinstance(txt, str): return []
    return [(int(a), int(b)) for a, b in re.findall(r"(?:TRANSMEM|INTRAMEM)\s+(\d+)\.\.(\d+)", txt)]

def job(args):
    fid, seqs, tm, mapped, BIN = args
    if os.path.exists(os.path.join(ALN, f"{fid}.json")):
        return fid, "exists", None
    try:
        kept, hpos, st = pl.align_family(fid, seqs, TMP, BIN)
        if st["cols_kept"] < 50:
            return fid, "too few columns", st
        pl.write_fasta(kept, os.path.join(ALN, f"{fid}.fa"))
        json.dump({"hpos": hpos, "tm": tm, "tm_mapped": mapped, "n_taxa": len(kept), **st},
                  open(os.path.join(ALN, f"{fid}.json"), "w"))
        for ext in (".raw.fa", ".raw.fa.filtered", ".aln.fa"):
            p = os.path.join(TMP, fid + ext)
            if os.path.exists(p): os.remove(p)
        return fid, "ok", st
    except Exception as e:
        return fid, f"error {type(e).__name__}: {e}", None

if __name__ == "__main__":
    target = int(sys.argv[1])
    SPECIES = json.load(open(os.path.join(BM, "species.json"))); allsp = [s for v in SPECIES.values() for s in v]
    fam = json.load(open(os.path.join(CACHE, "families.json")))
    pep = pl.load_peptides(BM, allsp); orth = pl.load_orthologs(BM, allsp)
    up = pd.read_csv(os.path.join(CACHE, "uniprot_tm.tsv"), sep="\t", dtype=str)
    upseq = dict(zip(up["Entry"], up["Sequence"]))
    uptm = {r["Entry"]: tm_intervals(str(r.get("Transmembrane", ""))) + tm_intervals(str(r.get("Intramembrane", ""))) for _, r in up.iterrows()}
    g2u = json.load(open(os.path.join(CACHE, "gene2uniprot.json")))
    BIN = pl.env_bin()
    jobs, qc = [], {}
    for g in fam["sample_order"]:
        seqs, why = pl.assemble(g, allsp, orth, pep)
        qc[g] = why
        if seqs is None: continue
        mapped, tm = False, []
        for a in g2u.get(g, []):
            if upseq.get(a) == seqs["hsapiens"]:
                mapped, tm = True, uptm.get(a, []); break
        jobs.append((g, seqs, tm, mapped, BIN))
    print("QC:", pd.Series(qc).value_counts().to_dict(), flush=True)
    done, t0, results = 0, time.time(), {}
    with ProcessPoolExecutor(2) as ex:
        it = iter(jobs); pending = set()
        from concurrent.futures import wait, FIRST_COMPLETED
        for _ in range(4):
            a = next(it, None)
            if a: pending.add(ex.submit(job, a))
        while pending:
            fin, pending = wait(pending, return_when=FIRST_COMPLETED)
            for f in fin:
                fid, st, info = f.result(); results[fid] = st
                if st in ("ok", "exists"): done += 1
                if done % 50 == 0 and st == "ok": print(f"aligned {done} ({time.time()-t0:.0f}s)", flush=True)
            while done + len(pending) < target:
                a = next(it, None)
                if a is None: break
                pending.add(ex.submit(job, a))
    ok = [g for g in fam["sample_order"] if results.get(g) in ("ok", "exists")][:target]
    json.dump({"families": ok, "results": results, "qc": qc}, open(os.path.join(CACHE, "aligned.json"), "w"))
    print("DONE aligned", len(ok), "families in", round(time.time()-t0), "s;", pd.Series(results).value_counts().to_dict(), flush=True)
