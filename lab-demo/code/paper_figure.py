"""paper_figure.py WORKDIR OUTDIR [--max-degree 90] [--border 18]
Draws brain_figure.png in the style of Figure 1 (A, B, D), Ricard et al. 2024: red = lower, blue = higher connectivity in CUD. The colour limit defaults to the data, rounded up."""
import argparse, pathlib
import numpy as np, pandas as pd
import brainviz as bv
from brainviz import NCOL, plt, shot, to_rgb, turned
p = argparse.ArgumentParser(); p.add_argument("work"); p.add_argument("out")
p.add_argument("--max-degree", type=float)
p.add_argument("--border", type=float, default=18, help="parcel border thickness")
p.add_argument("--stamp", help="red note at the bottom")
a = p.parse_args(); A = pathlib.Path(a.work, "atlas"); out = pathlib.Path(a.out)
NETS = ["Visual","Som/Mot","DorsAttn","VentAttn","Limbic","Control","Default","Med-Temp","Thalamus","Striatum"]
FULL = ["Visual","Somatomotor","Dorsal Attention","Ventral Attention","Limbic","Frontoparietal","Default","Medial Temporal Lobe","Thalamus","Striatum"]
bv.use(a.work); bv.BORDER = a.border; CM = {"dec": bv.CM["red"], "inc": bv.CM["blue"]}  # the published colours: red = lower in CUD, blue = higher
deg = {d: pd.read_csv(out / f"degree_{d}.csv") for d in CM}
vmax = a.max_degree or bv.nice(max(t.Degree.max() for t in deg.values()))
at = bv.atlas("schaefer400"); SUB = [x.rsplit("-", 1)[0] for x in bv.tian()]
def brain(h, view, cort, sub): return bv.brain(h, view, bv.paint(at, cort), at.lab, sub, wall_color="#FFFFFF")

Y0, YS = .375, .625  # panel positions below are in page units; this maps them onto the figure
f = plt.figure(figsize=(13, 11.6 * YS)); bv.fonts()
def fit(box): return [box[0], (box[1] - Y0) / YS, box[2], box[3] / YS]
def img(box, im): ax = f.add_axes(fit(box)); ax.imshow(im); ax.axis("off"); return ax
def txt(x, y, s, **k): f.text(x, (y - Y0) / YS, s, **{"size": 15, "va": "center", **k})
# A: parcellation key
nc = np.array([to_rgb(NCOL[n]) for n in deg["inc"].Network])
txt(.02, .965, "A)", size=18); img([.04, .775, .225, .195], brain("lh", "lat", nc[:400], nc[400:])); img([.27, .775, .225, .195], brain("lh", "med", nc[:400], nc[400:]))
for i, n in enumerate([0, 1, 2, 3, 4, 5, 6, 9, 8, 7]):
    y = .965 - i * .0205; f.add_artist(plt.Line2D([.512], [(y - Y0) / YS], marker="o", ms=9, mfc=NCOL[NETS[n]], mec="k", mew=.8)); txt(.522, y, FULL[n], size=12)
g, _ = turned("lh"); im, cen = shot([(q, tuple(nc[400 + i])) for i, q in zip(range(16, 32), g)], (1, 0, 0), [1200, 1000], 31)
ax = img([.74, .775, .2, .19], im); ax.set_xlim(0, 1200); ax.set_ylim(1000, 0); z = 500 / 31
pts = sorted((600 + z * (q.center[1] - cen[1]), 500 - z * (q.center[2] - cen[2]), SUB[i]) for i, q in zip(range(16, 32), g))
for side, grp in ((-1, pts[:8]), (1, pts[8:])):
    for (x, y, s), ly in zip(sorted(grp, key=lambda q: q[1]), np.linspace(20, 980, 8)):
        ax.annotate(s, (x, y), (-60 if side < 0 else 1230, ly), ha="right" if side < 0 else "left", va="center", size=10, annotation_clip=False, arrowprops=dict(arrowstyle="-", lw=.7, shrinkA=1, shrinkB=0))
# B, C: degree maps
for x0, t, title, c in ((.04, "B)", "Lower Connectivity in CUD", "dec"), (.50, "C)", "Higher Connectivity in CUD", "inc")):
    rgb = CM[c](np.clip(deg[c].Degree / vmax, 0, 1))[:, :3]; txt(x0 - .02, .745, t, size=18); txt(x0 + .215, .745, title, size=18, ha="center")
    for dx, dy, h, v in ((0, .565, "lh", "lat"), (.215, .565, "rh", "lat"), (0, .395, "rh", "med"), (.215, .395, "lh", "med")):
        img([x0 + dx, dy, .212, .165], brain(h, v, rgb[:400], rgb[400:])); txt(x0 + dx + .008, dy + .018, h[0].upper(), size=11, color=".35")
def bar(box, cm, vert=False):
    ax = f.add_axes(fit(box)); g = np.linspace(0, 1, 256); ax.imshow(g[:, None] if vert else g[None], aspect="auto", cmap=cm, origin="lower"); ax.set_xticks([]); ax.set_yticks([])
bar([.948, .44, .012, .24], CM["dec"], True); bar([.965, .44, .012, .24], CM["inc"], True)
txt(.9625, .692, f"{vmax:g}", size=13, ha="center"); txt(.9625, .428, "0", size=13, ha="center"); txt(.937, .56, "Total Number of Edges", size=13, rotation=90, ha="center")
if (out / "SIMULATED").exists(): txt(.5, .383, "SIMULATED DATA: layout demo, not study results", size=12, color="crimson", weight="bold", ha="center")
if a.stamp and not (out / "SIMULATED").exists(): txt(.5, .383, a.stamp, size=12, color="crimson", weight="bold", ha="center")
f.savefig(out / "brain_figure.png", dpi=350, facecolor="white"); print("wrote", out / "brain_figure.png", "| limit", vmax)
