"""heatmap.py WORKDIR OUTDIR: network-by-network heatmaps in the style of Figure 1 (C, E), Ricard et al. 2024.
Paper layout:    [--inc inc.csv --dec dec.csv] [--max-edges 800] [--max-prop 0.3]   (432x432 binary masks; simulated without them)
Any parcellation: --matrix conn.csv (--atlas gordon | --table regions.csv) [--limit 0.5] [--title "..."]"""
import argparse, pathlib
import numpy as np, pandas as pd
from matplotlib.patches import Rectangle
import brainviz as bv, prepare
from brainviz import NCOL, plt
p = argparse.ArgumentParser(); p.add_argument("work"); p.add_argument("out"); p.add_argument("--inc"); p.add_argument("--dec")
for o in ("edges", "prop"): p.add_argument(f"--max-{o}", type=float)
p.add_argument("--matrix", help="region-by-region .csv/.tsv or .pconn.nii, connectivity values or a 0/1 mask"); p.add_argument("--atlas"); p.add_argument("--table", help="CSV: region, network, optional color")
p.add_argument("--limit", type=float); p.add_argument("--title", default=""); p.add_argument("--label", default="Mean connectivity"); p.add_argument("--stamp"); a = p.parse_args()
out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True); bv.use(a.work)

def general():
    """One heatmap for any regions and networks: mean connectivity, or counts and proportions for a 0/1 mask."""
    if bool(a.atlas) == bool(a.table): raise SystemExit("--matrix needs --atlas or --table, one of them")
    t = bv.table(a.matrix); named = not pd.api.types.is_numeric_dtype(t.iloc[:, 0]); rows = t.iloc[:, 0].astype(str).tolist() if named else None
    M = t.iloc[:, 1:].to_numpy(float) if named else t.to_numpy(float)
    if not named and M.shape[1] == len(M) + 1 and (M[:, 0] - M[0, 0] == np.arange(len(M))).all(): M = M[:, 1:]  # a column of row numbers
    if M.shape[0] != M.shape[1]: raise SystemExit(f"{a.matrix}: {M.shape[0]} rows but {M.shape[1]} columns. If the file has no header row, add one.")
    if named and str(a.matrix).split(".")[-1] != "nii" and [str(c) for c in t.columns[1:]] != rows: raise SystemExit("row and column names are not in the same order")
    if not np.allclose(M, M.T, atol=1e-4, equal_nan=True): raise SystemExit("the matrix is not symmetric")
    color = {}
    if a.table:
        r = pd.read_csv(a.table, sep=None, engine="python", keep_default_na=False); r.columns = [c.lower() for c in r.columns]; names, nets = r.region.astype(str).tolist(), r.network.astype(str).tolist()
        if "color" in r: color = {n: c for n, c in zip(nets, r.color) if c}
        if named:
            if miss := [x for x in rows if x not in names]: raise SystemExit(f"{len(miss)} matrix regions are not in the table, such as {miss[:3]}")
            nets = [nets[names.index(x)] for x in rows]
    else:
        at = bv.atlas(a.atlas); nets = at.net + [NETS[prepare.net(x)] for x in bv.tian()]
        if named: nets = [nets[i] for i in bv.match(at, rows)]
        elif a.atlas.lower() == "glasser": raise SystemExit("Glasser files come both left-first and right-first, so the matrix needs region names")
        elif len(M) in (len(at.names), len(at.names) + 32): nets = nets[:len(M)]; print(f"no region names: assuming {a.atlas} order")
    if len(nets) != len(M): raise SystemExit(f"{len(M)} matrix rows but {len(nets)} regions")
    nets = np.array(nets); skip = np.array([x.lower() in bv.BLANK for x in nets])
    if skip.any(): print(f"note: {skip.sum()} regions without a network are left out")
    if skip.all(): raise SystemExit("none of these regions has a network; give a --table")
    order = list(NCOL); N = sorted(set(nets[~skip]), key=lambda x: (order.index(bv.family(x)) if bv.family(x) else 99, x)); col = {**bv.network_colors(N), **color}
    np.fill_diagonal(M, np.nan); binary = np.isin(M[~np.isnan(M)], (0, 1)).all(); k = len(N); mean, count = np.full((k, k), np.nan), np.zeros((k, k))
    if (bad := int((np.isnan(M).sum(1) > 1).sum())): print(f"note: {bad} regions have missing values, which are ignored")
    for i, x in enumerate(N):
        for j, y in enumerate(N):
            v = M[np.ix_(nets == x, nets == y)]; v = v[~np.isnan(v)]; count[i, j] = v.sum() / (2 if i == j else 1); mean[i, j] = v.mean() if len(v) else np.nan
    pd.DataFrame(mean, N, N).to_csv(out / ("net_norm.csv" if binary else "net_mean.csv"))
    if binary: pd.DataFrame(count, N, N).to_csv(out / "net_raw.csv")
    lim = a.limit or bv.nice(np.nanmax(np.abs(mean))); signed = np.nanmin(mean) < 0; lo = -lim if signed else 0; cm = bv.CM["diverging" if signed else "red"]; G = 2.4 if binary else 0; cmax = bv.nice(count.max())
    bv.fonts(); f = plt.figure(figsize=(8.4, 8.2)); ax = f.add_axes([.24, .25, .68, .68 * 8.4 / 8.2 * k / (k + G)]); ax.set_xlim(0, k + G); ax.set_ylim(0, k); ax.axis("off"); fs = min(13, 150 / k)
    for r in range(k):
        for q in range(k):
            for v, ok, off in (((count[r, q] / cmax, q <= r, 0), (mean[r, q] / lim, q >= r, G)) if binary else (((mean[r, q] - lo) / (lim - lo), True, 0),)):
                if ok: ax.add_patch(Rectangle((q + off, r), 1, 1, ec="k", lw=.8, fc="#ECEAEC" if np.isnan(v) or binary and v == 0 else cm(min(max(v, 0), 1))))
        u = k / 30; c = col[N[r]]
        ax.add_patch(Rectangle((-1.5 * u, r + .04), u, .92, ec="k", lw=.8, fc=c, clip_on=False)); ax.add_patch(Rectangle((r + G + .04, -1.5 * u), .92, u, ec="k", lw=.8, fc=c, clip_on=False))
        ax.text(-2 * u, r + .5, N[r], ha="right", va="center", size=fs); ax.text(r + G + .7, -2 * u, N[r], ha="right", va="top", size=fs, rotation=45, rotation_mode="anchor")
    f.text(.58, ax.get_position().y1 + .025, a.title, size=18, ha="center", va="center")
    for x0, t, l, h in (((.3, "Number of edges (upper left)", 0, cmax), (.64, "Proportion of possible edges (lower right)", 0, lim)) if binary else ((.45, a.label, lo, lim),)):
        b = f.add_axes([x0, .045, .24, .02]); b.imshow(np.linspace(0, 1, 256)[None], aspect="auto", cmap=cm); b.set_xticks([]); b.set_yticks([])
        f.text(x0 + .12, .08, t, size=11, ha="center", va="center"); f.text(x0 - .008, .055, f"{l:g}", size=11, ha="right", va="center"); f.text(x0 + .248, .055, f"{h:g}", size=11, va="center")
    if a.stamp: f.text(.5, .015, a.stamp, size=12, color="crimson", weight="bold", ha="center", va="center")
    f.savefig(out / "network_heatmap.png", dpi=300, facecolor="white"); print("wrote", out / "network_heatmap.png", "| colour limits", lo, lim); raise SystemExit
NETS = prepare.NETS
if a.matrix: general()

roi, ids = prepare.regions(a.work); inc, dec = prepare.masks(out, roi, a.inc, a.dec)
size = np.bincount(ids, minlength=10)
pairs = np.outer(size, size).astype(float); np.fill_diagonal(pairs, size * (size - 1) / 2)
Z = np.eye(10, dtype=int)[ids]
net = {}
for name, m in (("inc", inc), ("dec", dec)):
    c = (Z.T @ m @ Z).astype(float); c[np.diag_indices(10)] /= 2
    assert np.triu(c).sum() == m.sum() / 2
    net["raw", name], net["norm", name] = c, c / pairs
    for k in ("raw", "norm"): pd.DataFrame(net[k, name], NETS, NETS).to_csv(out / f"net_{k}_{name}.csv")
CM = {"dec": bv.CM["red"], "inc": bv.CM["blue"]}  # the published colours: red = lower in CUD, blue = higher
emax = {"raw": a.max_edges or bv.nice(max(net["raw", d].max() for d in CM)), "norm": a.max_prop or bv.nice(max(net["norm", d].max() for d in CM))}
f = plt.figure(figsize=(13, 5)); bv.fonts()
def txt(x, y, s, **k): f.text(x, y, s, **{"size": 15, "va": "center", **k})
def bar(box, cm): ax = f.add_axes(box); ax.imshow(np.linspace(0, 1, 256)[None], aspect="auto", cmap=cm); ax.set_xticks([]); ax.set_yticks([])
# As in the published figure: upper-left triangle = lower in CUD, lower-right = higher. Left panel counts, right panel proportions.
for x0, t, k in ((.115, "Total Number of Edges", "raw"), (.515, "Normalized Proportion", "norm")):
    txt(x0 + .185, .965, t, size=18, ha="center"); ax = f.add_axes([x0, .235, .37, .69]); G = 2.4; left = k == "raw"
    for r in range(10):
        for q in range(10):
            for c, ok, off in (("dec", q <= r, 0), ("inc", q >= r, G)):
                if ok:
                    v = net[k, c][r, q]; ax.add_patch(Rectangle((q + off, r), 1, 1, ec="k", lw=.8, fc="#ECEAEC" if v == 0 else CM[c](min(v / emax[k], 1))))
        ax.add_patch(Rectangle((-.5, r + .04) if left else (10 + G + .12, r + .04), .36, .92, ec="k", lw=.8, fc=NCOL[NETS[r]], clip_on=False))
        ax.add_patch(Rectangle((r + G + .04, -.5), .92, .36, ec="k", lw=.8, fc=NCOL[NETS[r]], clip_on=False))
        ax.text(-.7 if left else 12.95, r + .5, NETS[r], ha="right" if left else "left", va="center", size=14)
    ax.set_xlim(0, 10 + G); ax.set_ylim(0, 10); ax.axis("off"); b = x0 + .15
    for y, c, s in ((.13, "dec", "Lower in CUD (upper left)"), (.09, "inc", "Higher in CUD (lower right)")):
        txt(b - .025, y + .013, s, size=12, ha="right"); bar([b, y, .18, .027], CM[c])
    txt(b - .005, .111, "0", size=12, ha="right"); txt(b + .186, .111, f"{emax[k]:g}", size=12)
if (out / "SIMULATED").exists(): txt(.5, .02, "SIMULATED DATA: layout demo, not study results", size=12, color="crimson", weight="bold", ha="center")
if a.stamp and not (out / "SIMULATED").exists(): txt(.5, .02, a.stamp, size=12, color="crimson", weight="bold", ha="center")
f.savefig(out / "network_heatmaps.png", dpi=350, facecolor="white"); print("wrote", out / "network_heatmaps.png", "| limits", emax)
