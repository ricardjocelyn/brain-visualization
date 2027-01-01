"""brain_map.py WORKDIR OUT.png (--atlas NAME [--values table.csv | --networks] | --vertex FILE) [options]
Any map with one number per region or per surface point: gradients, degree, thickness, t-statistics. One lettered panel per map."""
import argparse
import numpy as np, matplotlib
import brainviz as bv
p = argparse.ArgumentParser(); p.add_argument("work"); p.add_argument("out")
p.add_argument("--atlas", help="schaefer100..1000[-7n], glasser, gordon, dk, or a label file (left,right for pairs)")
p.add_argument("--values", help="table: region column plus one numeric column per map"); p.add_argument("--vertex", help="per-vertex file, or left,right pair")
p.add_argument("--networks", action="store_true", help="a panel of the atlas coloured by network, before any maps"); p.add_argument("--columns", type=int, help="panels per row, default 2"); p.add_argument("--gaps", action="store_true", help="leave the gaps between regions that Gordon has")
p.add_argument("--maps", help="maps to draw, counted from 1, such as 1,2,3"); p.add_argument("--titles", help="comma-separated")
p.add_argument("--cmap", default="viridis", help="any matplotlib name, or diverging, red, blue"); p.add_argument("--limit", type=float, help="colour limit; default is the data's own")
p.add_argument("--range", help="low,high limits for values far from zero, such as 1.5,4 for thickness")
p.add_argument("--shared", action="store_true", help="same colour limits for every map"); p.add_argument("--flip", default="", help="maps whose sign to flip, such as 2,3")
p.add_argument("--align", help="reference in the same format: flips each map to correlate positively with it"); p.add_argument("--label", default="Value")
p.add_argument("--border", type=float, default=26, help="0 for none"); p.add_argument("--stamp", help="red note at the bottom, for demo data")
a = p.parse_args(); bv.use(a.work); bv.BORDER = a.border
if not a.atlas and not a.vertex: p.error("give --atlas or --vertex")
if a.atlas and not (a.values or a.vertex or a.networks): p.error("give --values, --vertex or --networks")
at = bv.atlas(a.atlas) if a.atlas else None; at = bv.fill(at) if at and a.atlas.lower() == "gordon" and not a.gaps else at; edges = at and at.lab; panels = []
if a.networks:
    if not at: p.error("--networks needs --atlas")
    if {str(x).lower() for x in at.net} <= set(bv.BLANK): raise SystemExit(f"{a.atlas} comes without networks")
    col = bv.network_colors(at.net); rgb = bv.paint(at, [matplotlib.colors.to_rgb(col[x]) for x in at.net])
    title = {"glasser": "Glasser 360", "gordon": "Gordon 333"}.get(a.atlas.lower()) or (f"Schaefer {len(at.names)}" if a.atlas.lower().startswith("schaefer") else "Networks")
    panels.append(dict(title=title, rgb=rgb, edges=edges, legend={n: c for n, c in col.items() if c != bv.NONE}))
    if bv.NONE in col.values(): print("note: grey regions have no assigned network")
    if not (a.values or a.vertex): bv.page([{**panels[0], "title": a.titles or title}], a.out, stamp=a.stamp); raise SystemExit
def load(f):
    """(names, flat values x maps used for limits and alignment, per-vertex dict, subcortex)"""
    if a.vertex:
        d, tabs, names = bv.vertex_data(f)
        if tabs: raise SystemExit("this file holds labels, not numbers: use the pfm-network-maps skill")
        return names, np.vstack([d["lh"], d["rh"]]), {h: bv.resample(d[h], h) for h in d}, None
    names, v = bv.region_values(f, at); return names, v, bv.paint(at, v), v[len(at.names):]
names, flat, vert, sub = load(a.vertex or a.values)
pick = [int(x) - 1 for x in a.maps.split(",")] if a.maps else list(range(len(names)))
if len(pick) > 12: raise SystemExit(f"{len(pick)} maps: choose up to 12 with --maps")
sign = np.ones(len(names))
for x in filter(None, a.flip.split(",")): sign[int(x) - 1] = -1
if a.align:
    ref = load(a.align)[1]
    if ref.shape != flat.shape: raise SystemExit("--align needs the same regions or vertices and the same maps")
    for i in pick:
        ok = ~np.isnan(flat[:, i] + ref[:, i]); r = np.corrcoef(flat[ok, i], ref[ok, i])[0, 1]; sign[i] = -1 if r < 0 else 1
        print(f"{names[i]}: r = {r:.2f} with the reference{', flipped' if r < 0 else ''}{'. WEAK: maps may be in a different order, so align with Procrustes first' if abs(r) < .5 else ''}")
flat = flat * sign; titles = [a.titles] if a.titles and len(pick) == 1 else a.titles.split(",") if a.titles else [names[i] for i in pick]
if len(titles) != len(pick): raise SystemExit("--titles needs one title per map")
both = {i: np.nanmin(flat[:, i]) < 0 < np.nanmax(flat[:, i]) for i in pick}; top = {i: float(np.nanmax(np.abs(flat[:, i]))) for i in pick}
for i, t in zip(pick, titles):
    div = any(both.values()) if a.shared else both[i]; hi = a.limit or (max(top.values()) if a.shared else top[i]) or 1.; lo = -hi if div else 0
    neg = not div and np.nanmax(flat[:, i]) <= 0 and top[i] > 0
    if neg: lo, hi = -hi, 0
    cm = bv.CM.get(a.cmap) or matplotlib.colormaps[a.cmap]
    if a.range: lo, hi = map(float, a.range.split(","))
    over = int(((flat[:, i] < lo - 1e-12) | (flat[:, i] > hi + 1e-12)).sum())
    print(f"{t}: range {np.nanmin(flat[:, i]):.3g} to {np.nanmax(flat[:, i]):.3g}, colour limits {lo:.4g} to {hi:.4g}" + (f", {over} values beyond the limit" if over else ""))
    def color(v): v = v * sign[i]; c = cm(np.clip((np.nan_to_num(v) - lo) / (hi - lo), 0, 1))[..., :3]; c[np.isnan(v)] = np.nan; return c
    s = None
    if sub is not None and not np.isnan(sub[:, i]).all(): s = np.where(np.isnan(c := color(sub[:, i])), matplotlib.colors.to_rgb(bv.NONE), c)
    panels.append(dict(title=t, rgb={h: color(vert[h][:, i]) for h in vert}, edges=edges, sub=s, bar=(cm, lo, hi, a.label)))
bv.page(panels, a.out, ncol=a.columns, stamp=a.stamp)
