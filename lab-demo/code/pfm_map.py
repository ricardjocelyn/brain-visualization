"""pfm_map.py WORKDIR OUT.png FILE [FILE ...] [options]
Individual or group network maps (template matching, Infomap): one network label per surface point, one lettered panel per map."""
import argparse, pathlib, sys
import numpy as np, pandas as pd
from matplotlib.colors import to_hex, to_rgb
import brainviz as bv
p = argparse.ArgumentParser(); p.add_argument("work"); p.add_argument("out"); p.add_argument("files", nargs="+", help=".dlabel/.dscalar/.dtseries.nii, left,right GIFTI pair, .npy or .csv")
p.add_argument("--key", choices=["auto", "dcan", "abcc15", "communities"], default="auto", help="what the numbers mean when the file has no names")
p.add_argument("--table", help="CSV with value,name and optional color columns; overrides everything else")
p.add_argument("--colors", choices=["family", "field"], default="family", help="family: same colours as the other skills. field: the file's own or the usual PFM colours")
p.add_argument("--maps", help="columns to draw from each file, counted from 1"); p.add_argument("--titles", help="separated by commas, or by | when a title has a comma in it"); p.add_argument("--columns", type=int); p.add_argument("--max-communities", type=int, default=20)
p.add_argument("--atlas", help="outline these regions instead of the networks"); p.add_argument("--border", type=float, default=26); p.add_argument("--stamp", help="red note at the bottom, for demo data")
a = p.parse_args(); bv.use(a.work); bv.BORDER = a.border
# Numbers written by DCAN template matching and by ReproTM (ABCC releases). 4, 6 and 17 are unused.
DCAN = {1:("Default","#FF0000"),2:("Visual","#00008C"),3:("Control","#FDFD00"),5:("DorsAttn","#01CB01"),7:("VentAttn","#009999"),8:("Salience","#000000"),
        9:("Action-Mode","#4B0098"),10:("SM dorsal","#34FEFD"),11:("SM lateral","#FE7E01"),12:("Auditory","#9833FE"),13:("Temp. pole","#003366"),
        14:("Med. temporal","#32FE33"),15:("Par. memory","#0001FD"),16:("Par-occipital","#FDFDCA"),18:("SCAN","#8F0069")}
KEYS = {"dcan": DCAN, "abcc15": {i + 1: v for i, v in enumerate(DCAN.values())}}  # abcc15: the 1-15 list in the ABCC documentation
def naming(vals, tabs, f):
    """{value: (name, colour or None)} for the non-zero values in one file."""
    if a.table:
        t = pd.read_csv(a.table, sep=None, engine="python"); t.columns = [c.lower() for c in t.columns]; d = {int(r["value"]): (str(r["name"]), r.get("color")) for _, r in t.iterrows()}
        if miss := [v for v in vals if v not in d]: raise SystemExit(f"--table has no row for values {miss}")
        return d
    if tabs and a.key == "auto":
        d = {int(k): (bv.short(n), to_hex(np.clip(c[:3], 0, 1))) for t in reversed(tabs) for k, (n, c) in t.items()}
        print(f"{f}: names come from the file"); return {v: d.get(v, (f"Unnamed {v}", None)) for v in vals}
    key = a.key
    if key == "auto":  # 16 or 18 present while 4, 6 and 17 are all absent is the DCAN/ReproTM pattern; community numbers have no such gaps
        key = "dcan" if set(vals) <= set(DCAN) and set(vals) & {16, 18} else "communities"
        print(f"{f}: no names in the file. " + ("Numbers follow the DCAN/ReproTM key, so that is used." if key == "dcan" else "The numbers do not identify the networks, so communities are numbered, not named. Use --key or --table if you know what they mean."))
    if key == "communities": return {v: (f"Community {v}", None) for v in vals}
    return {v: KEYS[key].get(v, (f"Unnamed {v}", None)) for v in vals}
maps = []
for f in a.files:
    d, tabs, names = bv.vertex_data(f); cols = [int(x) - 1 for x in a.maps.split(",")] if a.maps else range(d["lh"].shape[1])
    if len(maps) + len(cols) > 12: raise SystemExit(f"{f} has {len(names)} maps: choose up to 12 in total with --maps")
    for c in cols:
        x = {h: d[h][:, c] for h in d}; allv = np.concatenate(list(x.values())); ok = allv[~np.isnan(allv)]
        if not np.allclose(ok, ok.round()): raise SystemExit(f"{f}: these are continuous values, not network labels. Draw them with brain_map.py --vertex from brain-surface-figures.")
        x = {h: np.nan_to_num(v).round().astype(int).clip(0) for h, v in x.items()}; vals = sorted(set(np.concatenate(list(x.values()))) - {0}); vals = [int(v) for v in vals]
        pair = tabs if tabs and "," in f else [tabs[c]] if tabs else None; nm = {k: v for k, v in naming(vals, pair, f).items() if k in vals}
        size = {v: sum(int((q == v).sum()) for q in x.values()) for v in vals}; total = len(ok)
        if len(vals) > a.max_communities and all(n.startswith("Community") for n, _ in nm.values()):
            keep = sorted(vals, key=lambda v: -size[v])[:a.max_communities]; print(f"{f}: showing the {len(keep)} largest of {len(vals)} communities; the other {len(vals) - len(keep)} ({100 * sum(size[v] for v in vals if v not in keep) / total:.1f}% of cortex) are grey")
            x = {h: np.where(np.isin(q, keep), q, 0) for h, q in x.items()}; nm = {k: v for k, v in nm.items() if k in keep}
        title = pathlib.Path(f.split(",")[0]).name.split(".")[0] + (f", {names[c]}" if len(names) > 1 else ""); maps.append((title, x, nm, size, total))
titles = [a.titles] if a.titles and len(maps) == 1 else a.titles.split("|" if "|" in a.titles else ",") if a.titles else [m[0] for m in maps]
if len(titles) != len(maps): raise SystemExit(f"--titles needs {len(maps)} titles")
blank = lambda n: n.lower() in bv.BLANK or n.lower().startswith("unlabel")
allnames = list(dict.fromkeys(n for m in maps for n, _ in m[2].values())); col = bv.network_colors([n for n in allnames if not blank(n)])
own = {n: c for m in maps for n, c in m[2].values() if isinstance(c, str)}
if a.table: col.update(own)  # colours the user wrote down always win
elif a.colors == "field":
    if miss := [n for n in col if n not in own]: print("no field colour for", miss, "so family colours are used for those")
    col.update({n: c for n, c in own.items() if not blank(n)})
col.update({n: bv.NONE for n in allnames if blank(n)}); rows, table = [], []; at = bv.atlas(a.atlas) if a.atlas else None; at = bv.fill(at) if at and a.atlas.lower() == "gordon" else at
for t, (_, x, nm, size, total) in zip(titles, maps):
    lab = {h: bv.resample(x[h], h, True) for h in x}; lut = np.full((max([0, *nm]) + 1, 3), np.nan)
    for v, (n, _) in nm.items(): lut[v] = to_rgb(col[n])
    lab = {h: np.where(np.isin(q, list(nm)), q, 0) for h, q in lab.items()}
    rows.append(dict(title=t, rgb={h: lut[q] for h, q in lab.items()}, edges=at.lab if at else lab, legend={n: col[n] for n, _ in nm.values() if col[n] != bv.NONE}))
    table += [dict(map=t, value=v, network=n, vertices=size[v], percent_of_cortex=round(100 * size[v] / total, 2)) for v, (n, _) in nm.items()]
T = pd.DataFrame(table); out = pathlib.Path(a.out); T.to_csv(out.with_suffix(".csv"), index=False); print(T.to_string(index=False))
bv.page(rows, out, ncol=a.columns, stamp=a.stamp)
