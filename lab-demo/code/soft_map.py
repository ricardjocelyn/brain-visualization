"""soft_map.py WORKDIR OUT.png [--dim 256] [--trio 15,178,218] [--one 15] [--slices] [--values table.csv]
DiFuMo (Dadi et al. 2020), a soft parcellation: each region is a graded map, and neighboring regions overlap.
Default: a) all regions, b) three neighbors close up, c) one region's weights, d) how many regions overlap.
--slices: the same regions in MNI slices, with subcortex and cerebellum. --values: one number per region (columns region, value), spread by weight."""
import argparse, pathlib
import numpy as np, pandas as pd, nibabel as nib, matplotlib
import scipy.sparse as sp
from scipy.ndimage import map_coordinates
from scipy.sparse.csgraph import connected_components
import brainviz as bv
from brainviz import plt, to_rgb
p = argparse.ArgumentParser(); p.add_argument("work"); p.add_argument("out"); p.add_argument("--dim", type=int, default=256, choices=[64, 128, 256, 512, 1024])
p.add_argument("--trio", help="three neighboring regions for panel b, left hemisphere; default 15,178,218 for 256"); p.add_argument("--one", type=int, help="region for panel c; default 15 for 256")
p.add_argument("--slices", action="store_true"); p.add_argument("--at", default="-6,-58,8", help="x,y,z of the slices in mm"); p.add_argument("--values"); p.add_argument("--label", default="Value"); p.add_argument("--cmap", default="viridis")
p.add_argument("--level", type=float, default=.25, help="outline each region at this share of its peak"); p.add_argument("--border", type=float, default=18); p.add_argument("--stamp")
p.add_argument("--limit", type=float, help="colour limit for --values; default is the data's own"); p.add_argument("--save", help="also save the weights on the fsaverage surface, points x regions, as .npz"); a = p.parse_args()
if a.dim != 256 and not (a.slices or a.values or a.trio and a.one): p.error("region numbers differ between sizes, so give --trio and --one")
a.trio, a.one = a.trio or "15,178,218", a.one or 15
bv.use(a.work); bv.BORDER = a.border; bv.fonts(); V = bv.CM.get(a.cmap) or matplotlib.colormaps[a.cmap]
TF = "https://templateflow.s3.amazonaws.com"; MNI = f"{TF}/tpl-MNI152NLin2009cAsym/tpl-MNI152NLin2009cAsym"
img = nib.load(bv.get(f"difumo{a.dim}.nii.gz", f"{MNI}_res-02_atlas-DiFuMo_desc-{a.dim}dimensions_probseg.nii.gz")); inv = np.linalg.inv(img.affine); shape = img.shape[:3]
T = pd.read_csv(bv.get(f"difumo{a.dim}.csv", f"https://raw.githubusercontent.com/Parietal-INRIA/DiFuMo/master/difumo_labels/labels_{a.dim}_dictionary.csv")); T.columns = [c.strip().lower() for c in T.columns]
name = T["difumo_names"].astype(str); K = len(T); assert K == img.shape[3]
vox = np.asarray(img.dataobj, dtype="f4").reshape(-1, K); vox = sp.csr_matrix(vox / vox.max(0))  # each region as a share of its own peak
# Fluid and white-matter regions are part of the atlas but not of the grey matter, so they are left out of the maps.
csf = name.str.contains("cerebrospinal|ventricle|fluid", case=False).to_numpy(); wm = name.str.contains("fasciculus|forceps|corona radiata|corpus callosum|callosal body|internal capsule|radiation|fornix", case=False).to_numpy(); keep = ~(csf | wm)
def colour(k):
    n = name[k].lower(); f = bv.family(T["yeo_networks7"][k])
    for key, c in (("thalamus", "Thalamus"), ("caudate", "Striatum"), ("putamen", "Striatum"), ("accumbens", "Striatum"), ("pallidus", "Striatum"), ("amygdala", "Med-Temp"), ("hippocamp", "Med-Temp")):
        if key in n and not f: return to_rgb(bv.NCOL[c])
    return to_rgb("#C98F5A") if "cerebell" in n else to_rgb(bv.NCOL[f]) if f else to_rgb("#9A9A9A")
C = np.array([colour(k) for k in range(K)])
def interp(xyz):
    """Trilinear interpolation at mm coordinates, as a sparse (points x voxels) matrix."""
    v = xyz @ inv[:3, :3].T + inv[:3, 3]; b = np.floor(v).astype(int); f = v - b; n = len(v); r, c, w = [], [], []
    for o in np.ndindex(2, 2, 2):
        q = b + o; ok = ((q >= 0) & (q < shape)).all(1); ww = np.prod(np.where(o, f, 1 - f), 1); r.append(np.where(ok)[0]); c.append(np.ravel_multi_index(q[ok].T, shape)); w.append(ww[ok])
    return sp.csr_matrix((np.concatenate(w), (np.concatenate(r), np.concatenate(c))), (n, vox.shape[0]))
def surface_weights(h, H):
    """Mean weight through the cortical ribbon at each fsaverage vertex. fsaverage is in MNI305, so points go through FreeSurfer's MNI305-to-MNI152 matrix first."""
    M = np.array([[.9975, -.0073, .0176, -.0429], [.0146, 1.0009, -.0024, 1.5496], [-.0130, -.0093, .9971, 1.1840]])
    w = nib.load(bv.A / f"{h}.white.gii").darrays[0].data; q = nib.load(bv.get(f"{h}.pial.gii", f"{TF}/tpl-fsaverage/tpl-fsaverage_hemi-{H}_den-164k_pial.surf.gii")).darrays[0].data
    x = sum(interp((w + (q - w) * t) @ M[:, :3].T + M[:, 3]) @ vox for t in (.1, .3, .5, .7, .9)) / 5; x = x.toarray(); x[bv.open_wall(h)] = 0; return x
def outlines(h, x, lev, small=25):
    """Smooth outline of x = lev on the inflated mesh. Loops with fewer than `small` segments are specks and are dropped."""
    mesh, f, _ = bv.surface(h); pt = np.asarray(mesh.points); up = x > lev; t = f[(up[f] != up[f][:, :1]).any(1)]
    if not len(t): return np.zeros((0, 3)), np.zeros((0, 2), int)
    e = np.stack([t, np.roll(t, -1, 1)], 2); cross = up[e[..., 0]] != up[e[..., 1]]; key, i = np.unique(np.sort(e[cross], 1), axis=0, return_inverse=True); seg = i.reshape(-1, 2)
    s = (lev - x[key[:, 0]]) / (x[key[:, 1]] - x[key[:, 0]]); q = pt[key[:, 0]] + s[:, None] * (pt[key[:, 1]] - pt[key[:, 0]])
    lab = connected_components(sp.coo_matrix((np.ones(len(seg)), seg.T), (len(q),) * 2), False)[1]; return q, seg[np.bincount(lab[seg[:, 0]], minlength=lab.max() + 1)[lab[seg[:, 0]]] >= small]
def view(h, v, rgb, lines=(), size=(1800, 1100)):
    import pyvista as pv
    mesh, f, _ = bv.surface(h); s = (1 if h == "lh" else -1) * (1 if v == "med" else -1); w = bv.open_wall(h); c = rgb.copy(); c[w] = to_rgb(bv.WALL); m = mesh.copy(); m["rgb"] = (c * 255).astype(np.uint8); items = [(m, None)]; n = 0; P, S = [], []
    for x, lev in (*lines, (w.astype(float), .5)):
        q, g = outlines(h, x, lev); P.append(q); S.append(g + n); n += len(q)
    P, S = np.vstack(P) + [s * .6, 0, 0], np.vstack(S); items.append((pv.PolyData(P, lines=np.c_[np.full(len(S), 2), S].ravel()), "line")); return bv.trim(bv.shot(items, (s, 0, 0), list(size))[0])
def blend(x, c, full=.6):
    """Mix colours by weight and fade to white where every region is weak."""
    al = np.clip(x.max(1, keepdims=True) / full, 0, 1) ** .8; return 1 - al + al * (x @ c) / np.maximum(x.sum(1, keepdims=True), 1e-6)
def legend(ax, items, cols=3, dy=.27, dx=1.38):
    k = -(-len(items) // cols)
    for i, (n, c) in enumerate(items): ax(.35 + (i // k) * dx, .1 + dy * (i % k), n, c)
NET = [("Visual", "Visual"), ("Som/Motor", "Som/Mot"), ("DorsAttn", "DorsAttn"), ("VentAttn", "VentAttn"), ("Limbic", "Limbic"), ("Control", "Control"), ("Default", "Default")]

def figure(panels, out):
    n = len(panels); nc = min(n, 2); nr = -(-n // nc); w, ph = 4.5, 5.0; H = nr * ph + (.3 if a.stamp else 0); f = plt.figure(figsize=(w * nc, H))
    for i, q in enumerate(panels):
        r, c = divmod(i, nc); x0, top = c * w, H - r * ph
        def at(x, y, ww, hh): return [(x0 + x) / (w * nc), (top - y - hh) / H, ww / (w * nc), hh / H]
        def txt(x, y, s, **k): f.text((x0 + x) / (w * nc), (top - y) / H, s, va="center", **k)
        if n > 1: txt(.12, .24, chr(97 + i), size=17, weight="bold")
        txt(w / 2, .26, q["title"], size=13, ha="center")
        for j, im in enumerate(q["ims"]): ax = f.add_axes(at(.2 + (j % 2) * 2.08, .48 + (j // 2) * 1.62, 2.02, 1.56) if len(q["ims"]) == 4 else at(.3, .6, 3.9, 2.9)); ax.imshow(im, interpolation="antialiased"); ax.axis("off")
        def dot(x, y, s, col): f.add_artist(plt.Line2D([(x0 + x) / (w * nc)], [(top - 3.85 - y) / H], marker="o", ms=10, mfc=col, mec="k", mew=1.3)); txt(x + .15, 3.855 + y, s, size=10.5)
        if "legend" in q: legend(dot, q["legend"], q.get("cols", 3))
        else:
            cm, lo, hi, lab = q["bar"]; ax = f.add_axes(at(w / 2 - .95, 3.87, 1.9, .17)); ax.imshow(np.linspace(0, 1, 256)[None], aspect="auto", cmap=cm); ax.set_xticks([]); ax.set_yticks([]); txt(w / 2 - 1.02, 3.955, lo, size=11, ha="right"); txt(w / 2 + 1.02, 3.955, hi, size=11); txt(w / 2, 4.22, lab, size=11, ha="center")
    if a.stamp: f.text(.5, .13 / H, a.stamp, size=11, color="crimson", weight="bold", ha="center", va="center")
    f.savefig(out, dpi=300, facecolor="white"); print("wrote", out)

def slices():
    t1 = nib.load(bv.get("t1.nii.gz", f"{MNI}_res-01_desc-brain_T1w.nii.gz")); D = t1.get_fdata(); ti = np.linalg.inv(t1.affine); top = np.percentile(D[D > 0], 99.5); G = np.arange
    X, Y, Z = G(-74, 74.1, .5), G(-108, 76.1, .5), G(-66, 84.1, .5); at = list(map(float, a.at.split(","))); f = plt.figure(figsize=(13.5, 5.3)); names = "xyz"
    for j, (ax_, u, v, title) in enumerate(((0, Y, Z, "Sagittal"), (1, X, Z, "Coronal"), (2, X, Y, "Axial"))):
        U, W = np.meshgrid(u, v); q = np.zeros((U.size, 3)); o = [i for i in range(3) if i != ax_]; q[:, o[0]], q[:, o[1]], q[:, ax_] = U.ravel(), W.ravel(), at[ax_]
        g = map_coordinates(D, (q @ ti[:3, :3].T + ti[:3, 3]).T, order=1) / top; w = (interp(q) @ vox).toarray() * keep; w[g <= .02] = 0
        al = .85 * np.clip(w.max(1) / .6, 0, 1)[:, None] ** .8; base = np.where(g <= .02, 1, .25 + .7 * np.clip(g, 0, 1))[:, None]; rgb = base * (1 - al) + al * (w @ C) / np.maximum(w.sum(1, keepdims=True), 1e-6)
        ax = f.add_axes([.01 + j * .33, .2, .32, .68]); ax.imshow(np.clip(rgb, 0, 1).reshape(*U.shape, 3), origin="lower", extent=[u[0], u[-1], v[0], v[-1]], interpolation="antialiased"); ax.axis("off")
        for k in np.where(w.max(0) > a.level)[0]: ax.contour(u, v, w[:, k].reshape(U.shape), [a.level], colors="k", linewidths=.9)
        f.text(.17 + j * .33, .94, f"{title}, {names[ax_]} = {at[ax_]:g}", size=13, ha="center", va="center"); f.text(.02 + j * .33, .94, chr(97 + j), size=17, weight="bold", va="center")
        if j: f.text(.03 + j * .33, .24, "L", size=11, color=".35"); f.text(.315 + j * .33, .24, "R", size=11, color=".35")
    L = [(n, bv.NCOL[c]) for n, c in NET] + [("Thalamus", bv.NCOL["Thalamus"]), ("Striatum", bv.NCOL["Striatum"]), ("Med. temporal", bv.NCOL["Med-Temp"]), ("Cerebellum", "#C98F5A"), ("No network", "#9A9A9A")]
    for i, (n, c) in enumerate(L): x, y = .06 + (i % 6) * .155, .13 - (i // 6) * .065; f.add_artist(plt.Line2D([x], [y], marker="o", ms=10, mfc=c, mec="k", mew=1.3)); f.text(x + .012, y, n, size=10.5, va="center")
    f.savefig(a.out, dpi=300, facecolor="white"); print("wrote", a.out)

print(f"DiFuMo {K}: {csf.sum()} fluid and {wm.sum()} white-matter regions are left out of the maps")
if a.slices: slices(); raise SystemExit
S = {h: surface_weights(h, H) for h, H, _ in bv.HEMI}; G = {h: x * keep for h, x in S.items()}
if a.save: np.savez_compressed(a.save, **S, keep=keep)
both = np.vstack([G[h][~bv.open_wall(h)] for h in G]); cnt = (both > .1).sum(1)
print(f"cortex with two or more regions above 10% of their peak: {100 * (cnt > 1).mean():.0f}%, with none: {100 * (cnt == 0).mean():.0f}%; two or more above 25%: {100 * ((both > .25).sum(1) > 1).mean():.0f}%")
def four(c, l=lambda h: ()): return [view(h, v, c[h], l(h)) for h, v in bv.VIEWS]
every = lambda h: [(G[h][:, k], a.level) for k in np.where(G[h].max(0) > a.level)[0]]
if a.values:
    t = pd.read_csv(a.values, sep=None, engine="python"); t.columns = [c.lower() for c in t.columns]; val = np.full(K, np.nan); val[t.region.to_numpy(int) - 1] = t.value; ok = ~np.isnan(val) & keep; m = a.limit or np.nanmax(np.abs(val[ok])); lo = -m if np.nanmin(val[ok]) < 0 else 0
    c = {h: blend(G[h][:, ok], V(np.clip((val[ok] - lo) / (m - lo), 0, 1))[:, :3]) for h in G}; figure([dict(title=f"DiFuMo {K}", ims=four(c, every), bar=(V, f"{lo:.2f}".replace("-", "\u2212") if lo else "0", f"{m:.2f}", a.label))], a.out); raise SystemExit
trio = [int(x) - 1 for x in a.trio.split(",")]; one = a.one - 1; print("b:", [(k + 1, name[k]) for k in trio], "| c:", a.one, name[one])
X = S["lh"][:, trio] / S["lh"][:, trio].max(0); tc = np.array([to_rgb(x) for x in ("#E8344E", "#2E78C7", "#F2B824")])
side = "med" if (bv.surface("lh")[0].compute_normals(split_vertices=False).point_data["Normals"][:, 0] * X.max(1)).sum() > 0 else "lat"
im = view("lh", side, blend(X, tc, .7), [(X[:, i], l) for i in range(3) for l in (.1, .5)], (3600, 2200))
r, c = np.where(np.ptp(im.astype(int), 2) > 60); cy, cx, hh = (r.min() + r.max()) // 2, (c.min() + c.max()) // 2, int(.75 * max(np.ptp(r), np.ptp(c) * 2.9 / 3.9)); ww = int(hh * 3.9 / 2.9)  # zoom to the coloured part
im = np.pad(im, ((hh, hh), (ww, ww), (0, 0)), constant_values=255)[cy:cy + 2 * hh, cx:cx + 2 * ww]
pk = max(S[h][:, one].max() for h in S); steps = ["#F4F3F1", "#CFE3EE", "#4F9BC4", "#123C69"]; ov = {h: np.array([to_rgb(x) for x in steps])[np.clip((G[h] > .1).sum(1), 0, 3)] for h in G}
def low(v): return V(np.clip(v, 0, 1))[:, :3] * np.clip(v / .1, 0, 1)[:, None] + np.array(to_rgb("#F4F3F1")) * (1 - np.clip(v / .1, 0, 1)[:, None])
figure([dict(title=f"DiFuMo {K}: regions fade and overlap", ims=four({h: blend(G[h], C) for h in G}, every), legend=[(n, bv.NCOL[c]) for n, c in NET]),
        dict(title="Three neighbors, mixing where they overlap", ims=[im], legend=[(name[k], c) for k, c in zip(trio, tc)], cols=1),
        dict(title=f"One region: {name[one]}", ims=four({h: low(S[h][:, one] / pk) for h in S}, lambda h: [(S[h][:, one] / pk, l) for l in (.1, .5)]), bar=(V, "0", "100", "Weight (% of peak)")),
        dict(title="Regions at each point (above 10% of peak)", ims=four(ov), legend=list(zip(("None", "One", "Two", "Three or more"), steps)), cols=2)], a.out)
