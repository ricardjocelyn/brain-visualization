"""prepare.py WORKDIR OUTDIR [--inc inc.csv --dec dec.csv]
Masks are 432x432 binary CSVs (row-name column first) ordered Schaefer 1-400 then Tian S2 1-32.
Without --inc/--dec, SIMULATED masks are generated and a SIMULATED marker file is written."""
import argparse, pathlib
import numpy as np, pandas as pd, nibabel as nib
NETS = ["Visual","Som/Mot","DorsAttn","VentAttn","Limbic","Control","Default","Med-Temp","Thalamus","Striatum"]
# TempPar is folded into Default; globus pallidus and accumbens into Striatum.
KEY = [("Vis",0),("SomMot",1),("DorsAttn",2),("SalVentAttn",3),("Limbic",4),("Cont",5),("Default",6),("TempPar",6)]
def net(r):
    if r.startswith("17Networks"): return next(i for k, i in KEY if r.split("_")[2].startswith(k))
    return 7 if "HIP" in r or "AMY" in r else 8 if r.startswith("THA") else 9
def regions(work):
    """Region names and network numbers, in matrix order."""
    A = pathlib.Path(work, "atlas"); cort = [x.decode() for h in ("lh", "rh") for x in nib.freesurfer.read_annot(A / f"{h}.annot")[2][1:]]
    assert len(cort) == 400; roi = np.array(cort + (A / "tian_s2.txt").read_text().split()); return roi, np.array([net(r) for r in roi])
def masks(out, roi, finc=None, fdec=None):
    """(inc, dec) from files, or simulated ones plus a SIMULATED marker in the output folder."""
    if bool(finc) != bool(fdec): raise SystemExit("give both --inc and --dec, or neither")
    out.mkdir(parents=True, exist_ok=True); n = len(roi); marker = out / "SIMULATED"
    if finc:
        marker.unlink(missing_ok=True)
        def load(f):
            m = pd.read_csv(f).iloc[:, 1:].to_numpy()
            if m.shape != (n, n): raise SystemExit(f"{f}: expected {n}x{n}, got {m.shape}")
            if not np.array_equal(m, m.T): raise SystemExit(f"{f}: matrix is not symmetric")
            if not np.isin(m, (0, 1)).all(): raise SystemExit(f"{f}: matrix is not binary")
            return m.astype(int)
        inc, dec = load(finc), load(fdec)
    else:
        marker.write_text("Random placeholder masks. Not study results.\n")
        rng = np.random.default_rng(2024); iu = np.triu_indices(n, 1)
        def sim(edges, boosts, taken=None):
            w = rng.gamma(2, .5, n)
            for k, b in boosts.items(): w[[k in r for r in roi]] *= b
            q = (w[:, None] * w[None])[iu]
            if taken is not None: q = q * (taken[iu] == 0)
            m = np.zeros((n, n), int); s = rng.choice(len(q), edges, replace=False, p=q / q.sum())
            m[iu[0][s], iu[1][s]] = 1; return m + m.T
        # Edge totals and boosted regions loosely follow the published text, as corrected in 2025; everything else is random.
        inc = sim(4824, {"Default":1.6,"Cont":1.3,"pCunPCC":1.6,"PFCm":1.5,"CAU":2,"THA":1.5})
        dec = sim(3361, {"SalVentAttn":1.7,"SomMot":1.4,"Oper":1.6,"ExStr":1.4,"Default":1.2,"PUT":2.2}, inc)
    return inc, dec
if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("work"); p.add_argument("out"); p.add_argument("--inc"); p.add_argument("--dec"); a = p.parse_args()
    roi, ids = regions(a.work); out = pathlib.Path(a.out); inc, dec = masks(out, roi, a.inc, a.dec)
    for name, m in (("inc", inc), ("dec", dec)):
        pd.DataFrame({"ROI": roi, "Network": [NETS[i] for i in ids], "Degree": m.sum(1)}).to_csv(out / f"degree_{name}.csv", index=False)
        print(name, "edges", m.sum() // 2, "| cortical degree max", m.sum(1)[:400].max(), "| subcortical", m.sum(1)[400:].min(), "-", m.sum(1)[400:].max())
