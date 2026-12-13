
"""Drop sequences covering < 50% of kept columns; keep families with the shark, human and >= 34 species.
Writes .cache/final_families.json with the first N passing families in sample order."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as pl
CACHE = os.path.join(os.environ["CS_WORKDIR"], ".cache"); ALN = os.path.join(CACHE, "aln")
N = int(sys.argv[1])
order = json.load(open(os.path.join(CACHE, "families.json")))["sample_order"]
final, log = [], {}
for f in order:
    if not os.path.exists(os.path.join(ALN, f + ".json")): continue
    fa = os.path.join(ALN, f + ".fa"); orig = fa + ".orig"
    if not os.path.exists(orig): os.rename(fa, orig)
    A = pl.read_fasta(orig)
    cov = {n: sum(ch not in "-X" for ch in s) / len(s) for n, s in A.items()}
    keep = {n: s for n, s in A.items() if cov[n] >= 0.5}
    ok = "cmilii" in keep and "hsapiens" in keep and len(keep) >= 34
    pl.write_fasta(keep, fa)
    meta = json.load(open(os.path.join(ALN, f + ".json"))); meta["n_taxa_clean"] = len(keep)
    meta["dropped_low_coverage"] = sorted(set(A) - set(keep)); json.dump(meta, open(os.path.join(ALN, f + ".json"), "w"))
    log[f] = {"dropped": len(A) - len(keep), "ok": ok}
    if ok and len(final) < N: final.append(f)
json.dump({"families": final, "log": log}, open(os.path.join(CACHE, "final_families.json"), "w"))
print("checked", len(log), "| families failing:", sum(not v["ok"] for v in log.values()), "| sequences dropped:", sum(v["dropped"] for v in log.values()), "| final:", len(final))
