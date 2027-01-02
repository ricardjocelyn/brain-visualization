"""brainviz.py: shared engine for the brain figure skills. One brain, one set of network colours, one input convention.
Everything is drawn on fsaverage; fsLR 32k and coarser fsaverage data are resampled for display."""
import pathlib, re, urllib.request
import numpy as np, pandas as pd, nibabel as nib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.font_manager
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

nib.imageglobals.logger.setLevel(40)  # silence a harmless header notice

# ---- style shared by every figure
RED, BLUE = ["#FFF9F4","#F9C9B6","#ED826E","#E44A40","#B91C2F"], ["#FAFCFF","#C0DCEC","#70AFDA","#4682C8","#264B9C"]  # matched to the paper
CM = {"red": LinearSegmentedColormap.from_list("red", RED), "blue": LinearSegmentedColormap.from_list("blue", BLUE),
      "diverging": LinearSegmentedColormap.from_list("diverging", BLUE[::-1] + ["#FCFBFA"] + RED)}
NCOL = {"Visual":"#6F1D80","Som/Mot":"#4F83BD","DorsAttn":"#1E7A35","VentAttn":"#9B45A8","Limbic":"#DDE9A0","Control":"#F39C1F","Default":"#E8344E",
        "Med-Temp":"#436D98","Thalamus":"#C3DFC1","Striatum":"#1F7560",  # the ten in Ricard et al.; the rest extend them for finer network maps
        "CingOperc":"#9B45A8","Salience":"#DE86CF","Auditory":"#2B5288","Language":"#3AA99B","TempPole":"#DDE9A0","ParMemory":"#F8D65C","MedPar":"#7EA1E6","ParOcc":"#81B22D","SCAN":"#22A7DB"}
WALL, NONE, BLANK = "#ABA39E", "#BDB8B5", ("", "none", "unassigned", "unknown", "???", "noise", "nan", "0")
SYN = [("Salience", r"^sal(ience)?$"), ("VentAttn", r"^van$|^sal.*ventattn|^vent.*att|^salience/vent"), ("DorsAttn", r"^dan$|dors.*att"), ("SCAN", r"^scan$|somato-?cognitive"),
       ("Auditory", r"^aud"), ("Language", r"^lang"), ("CingOperc", r"^con?$|^cingulo-?operc|^cingoperc|action-?mode"), ("ParMemory", r"^pmn$|parietal-?memory|^par.*memory|parmem"), ("MedPar", r"^med.*pariet|cingulo-?pariet"),
       ("ParOcc", r"^pon$|^par-occ|pariet(o|al)-?occ|parocc|retrosplenial-?temporal"), ("TempPole", r"^t-?pole|^temp\.-pole|temporal-?pole|^temppole"), ("Med-Temp", r"^mtl$|^med.*temp"), ("Default", r"^dmn|^default|^temppar"),
       ("Visual", r"^vis"), ("Som/Mot", r"^sm|^som|^sensorimotor|^motor"), ("Control", r"^cont|^fpn?$|^fronto-?par"), ("Limbic", r"^limb"), ("Thalamus", r"^thal"), ("Striatum", r"^stri")]
def family(name):
    """The colour family a network name belongs to, whatever the source calls it (DMN, Default_Parietal, default...)."""
    k = str(name).strip().lower().replace(" ", "-"); return next((f for f, r in SYN if re.search(r, k)), None)
SHORT = {"Visual":"vis visual", "Som/Motor":"sommot sommotor somatomotor somatosensory sensorimotor smn", "DorsAttn":"dan dorsattn dorsalattn dorsalattention", "VentAttn":"van ventattn ventralattn ventralattention salventattn",
         "Limbic":"limbic", "Control":"cont control fpn frontoparietal", "Default":"dmn default defaultmode", "CingOperc":"con cingoperc cingulooperc cinguloopercular", "Action-Mode":"actionmode", "Salience":"sal salience",
         "SM hand":"smhand", "SM mouth":"smmouth", "SM dorsal":"smd somatomotordorsal sensorimotordorsal", "SM lateral":"sml somatomotorlateral sensorimotorlateral", "SCAN":"scan somatocognitiveaction", "Auditory":"aud auditory",
         "Temp. pole":"tpole temporalpole", "Med. temporal":"mtl medialtemporal medialtemporallobe", "Par. memory":"pmn parietalmemory", "Med. parietal":"medialparietal", "Par-occipital":"pon parietooccip parietooccipital parietaloccipital"}
_short = {v: k for k, vs in SHORT.items() for v in vs.split()}
def short(name):
    """The label used in figures: 'default mode', DMN and Default_Mode_net all become Default. Unknown names are only tidied."""
    n = re.sub(r"_net$", "", str(name).strip()); return _short.get(re.sub(r"[^a-z0-9]", "", n.lower()), n.replace("_", " "))
def network_colors(names):
    """One colour per network. The same network gets the same colour in every figure; subdivisions get shades of it."""
    out, fam = {}, {}
    for n in dict.fromkeys(map(str, names)):
        if n.lower() in BLANK: out[n] = NONE
        else: fam.setdefault(family(n) or n, []).append(n)
    pal = {**NCOL, **({"VentAttn": "#3AA99B"} if "CingOperc" in fam else {})}  # the two sit side by side in finer maps
    spare = [f for f in fam if f not in NCOL]
    for f, ns in fam.items():
        base = np.array(to_rgb(pal[f]) if f in NCOL else matplotlib.colors.hsv_to_rgb([(.61 + .618034 * spare.index(f)) % 1, (.45, .75, .6)[spare.index(f) % 3], (.9, .7, .5)[spare.index(f) % 3]]))
        for i, n in enumerate(ns):
            t = 0 if len(ns) == 1 else np.linspace(0 if len(ns) == 2 else -.35, .6, len(ns))[i]; out[n] = to_hex(base * (1 + t) if t < 0 else base + (1 - base) * t)
    return out
def fonts():
    have = {x.name for x in matplotlib.font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = [x for x in ("Arial", "Liberation Sans", "DejaVu Sans") if x in have]
def nice(x):
    """Round a limit up to one digit."""
    s = 10 ** np.floor(np.log10(x)) if x > 0 else 1; return float(np.ceil(x / s - 1e-9) * s) if x > 0 else 1.

# ---- files
A = None
def use(work): global A; A = pathlib.Path(work, "atlas")
def get(name, url):
    p = A / name
    if not p.exists(): t = p.with_name(p.name + ".part"); urllib.request.urlretrieve(url, t); t.rename(p)
    return p
HEMI = (("lh", "L", "CIFTI_STRUCTURE_CORTEX_LEFT"), ("rh", "R", "CIFTI_STRUCTURE_CORTEX_RIGHT"))
SIZES = {32492: "fslr", 163842: "fsa", 40962: "fsa", 10242: "fsa", 2562: "fsa"}
_near = {}
def resample(v, h, labels=False):
    """One hemisphere, (vertices,) or (vertices, maps), to fsaverage 164k. Medial wall and missing data are NaN (labels: 0)."""
    n = len(v)
    if n not in SIZES: raise SystemExit(f"{n} vertices in one hemisphere is not fsLR 32k or fsaverage 3-7")
    if n == 163842: return v
    if (n, h) not in _near:
        full = nib.load(A / f"{h}.sphere.gii").darrays[0].data; src = nib.load(A / f"{h}.fslr32k.gii").darrays[0].data if n == 32492 else full[:n]
        unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True); d, i = cKDTree(unit(src)).query(unit(full), 3)
        w = 1 / np.maximum(d, 1e-6); _near[n, h] = i, w / w.sum(1, keepdims=True)
    i, w = _near[n, h]
    if labels:  # the label with the most weight among the three nearest vertices
        L = v[i]; score = np.stack([(w * (L == L[:, [j]])).sum(1) for j in range(3)], 1); return L[np.arange(len(L)), score.argmax(1)]
    x, ww = v[i].astype(float), w if v.ndim == 1 else w[..., None]; ok = ~np.isnan(x); s = (ok * ww).sum(1)
    with np.errstate(invalid="ignore"): return np.where(s >= .5, (np.where(ok, x, 0.) * ww).sum(1) / s, np.nan)
def cifti(f):
    """(maps, {hemi: vertices x maps}, label tables or None, map names), with NaN where the file has no cortex data."""
    im = nib.load(f); d = np.atleast_2d(np.asarray(im.dataobj)); ax = [im.header.get_axis(i) for i in range(d.ndim)]
    if not isinstance(ax[1], nib.cifti2.BrainModelAxis): raise SystemExit(f"{f}: not a dense (per-vertex) CIFTI")
    res = {}
    for h, _, s in HEMI:
        full = np.full((ax[1].nvertices.get(s, 32492), len(d)), np.nan)
        for name, sl, bm in ax[1].iter_structures():
            if name == s: full[bm.vertex] = d[:, sl].T
        res[h] = full
    if any(not str(n).startswith("CIFTI_STRUCTURE_CORTEX") for n, *_ in ax[1].iter_structures()): print("note: subcortical voxels in this file are not drawn")
    names = [str(x) for x in ax[0].name] if hasattr(ax[0], "name") else [f"Map {i + 1}" for i in range(len(d))]
    return res, [dict(t) for t in ax[0].label] if hasattr(ax[0], "label") else None, names
def split(x, src):
    """A both-hemispheres array, left first, to {hemi: vertices x maps}."""
    if x.shape[0] not in (59412, *(2 * n for n in SIZES)) and x.ndim == 2: x = x.T
    x = x.reshape(len(x), -1).astype(float)
    if len(x) == 59412:  # fsLR 32k without the medial wall
        ax = nib.load(glasser()).header.get_axis(1); full = np.full((64984, x.shape[1]), np.nan)
        for s, sl, bm in ax.iter_structures(): full[bm.vertex + (32492 if "RIGHT" in str(s) else 0)] = x[sl]
        x = full
    elif len(x) == 64984:
        keep = np.zeros(64984, bool)
        for s, _, bm in nib.load(glasser()).header.get_axis(1).iter_structures(): keep[bm.vertex + (32492 if "RIGHT" in str(s) else 0)] = True
        x[~keep] = np.nan
    elif len(x) // 2 not in SIZES: raise SystemExit(f"{src}: {len(x)} rows match neither the atlas nor a known surface")
    return {"lh": x[:len(x) // 2], "rh": x[len(x) // 2:]}
def vertex_data(path):
    """Per-vertex data from CIFTI, a left,right pair of GIFTI/annot/mgh files, or a .npy/.csv/.txt array. Same return as cifti()."""
    fs = str(path).split(",")
    if len(fs) == 1 and fs[0].endswith(".nii"): return cifti(fs[0])
    if len(fs) == 1:
        x = np.load(fs[0]) if fs[0].endswith(".npy") else pd.read_csv(fs[0], header=None, sep=None, engine="python").to_numpy(float)
        d = split(x, fs[0]); return d, None, [f"Map {i + 1}" for i in range(d["lh"].shape[1])]
    res, tabs, names = {}, [], None
    for (h, *_), f in zip(HEMI, fs):
        if f.endswith(".annot"): v, c, n = nib.freesurfer.read_annot(f); res[h] = v[:, None].astype(float); tabs.append({i: (x.decode(), (*c[i, :3] / 255, 1)) for i, x in enumerate(n)})
        elif f.endswith(".gii"):
            g = nib.load(f); res[h] = np.stack([a.data for a in g.darrays], 1).astype(float); names = names or [a.meta.get("Name") or f"Map {i + 1}" for i, a in enumerate(g.darrays)]
            if g.labeltable.labels and g.darrays[0].intent == 1002: tabs.append({x.key: (x.label, x.rgba) for x in g.labeltable.labels})
        else: res[h] = np.asarray(nib.load(f).dataobj).reshape(-1, 1).astype(float)
    return res, tabs or None, names or ["Map 1"]  # with two files, tabs holds one table per hemisphere

# ---- parcellations
XCP = "https://s3.amazonaws.com/openneuro.org/ds006192/atlases"  # the XCP-D atlas collection
def glasser(): return get("glasser.dlabel.nii", f"{XCP}/atlas-Glasser/atlas-Glasser_space-fsLR_den-91k_dseg.dlabel.nii")
def canon(s):
    """(hemisphere, bare name), so L_V1_ROI, Left_V1, lh.V1 and V1_L all match."""
    s = re.sub(r"^(7|17)networks_", "", str(s).strip().lower()); s = re.sub(r"^ctx[-_]", "", s); s = re.sub(r"_roi$", "", s); hemi = ""
    while m := re.match(r"(lh|rh|left|right|l|r)[-_. ](.+)", s): hemi, s = m[1][0], m[2]
    if not hemi and (m := re.match(r"(.+)[-_. ](lh|rh|left|right|l|r)$", s)): s, hemi = m[1], m[2][0]
    return hemi, s
class Atlas:
    """names, net (network per region) and lab ({hemi: region number per fsaverage vertex, 0 = none})."""
    def __init__(s, name, names, net, lab, alias=()): s.name, s.names, s.net, s.lab, s.alias = name, list(names), [short(x) for x in net], lab, alias
def atlas(spec):
    """schaefer100..schaefer1000 (add -7n for 7 networks), glasser, gordon, dk, or your own label file: a .dlabel.nii, or left,right .label.gii/.annot."""
    k = spec.lower()
    if m := re.fullmatch(r"schaefer(\d+)(-7n|-17n)?", k):
        nn = 7 if m[2] == "-7n" else 17; url = "https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/FreeSurfer5.3/fsaverage/label"
        lab, names = {}, []
        for h, *_ in HEMI:
            v, _, n = nib.freesurfer.read_annot(get(f"{h}.{k}.annot", f"{url}/{h}.Schaefer2018_{m[1]}Parcels_{nn}Networks_order.annot"))
            lab[h] = np.where(v > 0, v + len(names), 0); names += [x.decode() for x in n[1:]]
        assert len(names) == int(m[1]); return Atlas(spec, names, [x.split("_")[2] for x in names], lab)
    if k in ("glasser", "gordon"):
        K = k.capitalize(); f = glasser() if k == "glasser" else get("gordon.dlabel.nii", f"{XCP}/atlas-Gordon/atlas-Gordon_space-fsLR_den-91k_dseg.dlabel.nii")
        t = pd.read_csv(get(f"{k}.tsv", f"{XCP}/atlas-{K}/atlas-{K}_dseg.tsv"), sep="\t", keep_default_na=False); d, _, _ = cifti(f)
        assert (t["index"] == np.arange(1, len(t) + 1)).all()
        lab = {h: resample(np.nan_to_num(d[h][:, 0]).astype(int), h, True) for h in d}
        return Atlas(spec, t.label, t["community_yeo" if k == "glasser" else "network_label"], lab, t.cifti_label)
    if k in ("dk", "aparc", "desikan-killiany"):
        u = "https://templateflow.s3.amazonaws.com/tpl-fsaverage/tpl-fsaverage_hemi-{}_den-164k_atlas-Desikan2006_seg-aparc_desc-curated_dseg.label.gii"
        d, tabs, _ = vertex_data(",".join(str(get(f"{h}.dk.label.gii", u.format(H))) for h, H, _ in HEMI))
    else:
        if not all(pathlib.Path(x).exists() for x in spec.split(",")): raise SystemExit(f"unknown atlas or missing file: {spec}")
        d, tabs, _ = vertex_data(spec)
    if not tabs: raise SystemExit(f"{spec}: no label table in this file, so the regions have no names")
    names, lab, seen = [], {}, {}
    for j, (h, H, _) in enumerate(HEMI):
        tab, v = tabs[min(j, len(tabs) - 1)], np.nan_to_num(d[h][:, 0]).astype(int); new = np.zeros(len(v), int)
        for key in sorted(tab):
            n = str(tab[key][0])
            if not (v == key).any() or n.lower() in (*BLANK, "unknown", "medial_wall", "medialwall", "corpuscallosum", "freesurfer_defined_medial_wall"): continue
            full = n if canon(n)[0] or len(tabs) == 1 else f"{H}_{n}"
            if full not in seen: names.append(full); seen[full] = len(names)
            new[v == key] = seen[full]
        lab[h] = resample(new, h, True)
    return Atlas(spec, names, ["None"] * len(names), lab)
def fill(at):
    """Grow regions into the gaps between them, as maps of Gordon are usually drawn. The medial wall stays empty."""
    lab = {}
    for h in at.lab:
        v, x = at.lab[h].copy(), nib.load(A / f"{h}.sphere.gii").darrays[0].data; gap = (v == 0) & ~open_wall(h)
        v[gap] = v[v > 0][cKDTree(x[v > 0]).query(x[gap])[1]]; lab[h] = v
    return Atlas(at.name, at.names, at.net, lab, at.alias)
def tian(): return (A / "tian_s2.txt").read_text().split()

# ---- values per region
def match(at, regions):
    """Row number in the atlas (then Tian S2) for each name. Stops on unknown or ambiguous names instead of guessing."""
    idx = {}; n = len(at.names)
    for lst in (at.names, at.alias):
        for i, x in enumerate(lst): idx.setdefault(canon(x), i)
    exact = {x: n + i for i, x in enumerate(tian())}; out = []; bad = []
    for r in map(str, regions):
        i = exact.get(r, idx.get(canon(r)))
        if i is None: bad.append(r)
        out.append(i)
    if bad: raise SystemExit(f"{len(bad)} region names are not in {at.name}, such as {bad[:4]}. Its names look like {at.names[:2]}. Names need a hemisphere (L_ or R_) where the atlas has one.")
    if len(set(out)) < len(out): raise SystemExit("some regions appear more than once in the table")
    return np.array(out)
def table(path):
    """A region table from .csv/.tsv or a parcellated CIFTI (.pscalar.nii, .ptseries.nii, .pconn.nii). One-row tables with a column per region are turned."""
    if str(path).endswith(".nii"):
        im = nib.load(path); ax = [im.header.get_axis(i) for i in (0, 1)]
        if not isinstance(ax[1], nib.cifti2.ParcelsAxis): raise SystemExit(f"{path}: this is per surface point, so use --vertex")
        d = np.asarray(im.dataobj).T; cols = ax[0].name if hasattr(ax[0], "name") else [f"Map {i + 1}" for i in range(d.shape[1])]
        t = pd.DataFrame(d, columns=[str(c) for c in cols]); t.insert(0, "region", [str(x) for x in ax[1].name]); return t
    t = pd.read_csv(path, sep=None, engine="python")
    return t.T.rename_axis("region").set_axis(["Value"], axis=1).reset_index() if len(t) == 1 and t.shape[1] > 20 else t
def region_values(path, at):
    """Table with a region column and one numeric column per map -> (map names, array of regions x maps). Regions not in the table are NaN.
    Without names, rows must be in atlas order. A square 0/1 matrix is turned into degree."""
    n = len(at.names); t = table(path); low = {str(c).lower(): c for c in t.columns}
    key = next((low[k] for k in ("region", "roi", "label", "parcel", "name", "regions") if k in low), None)
    if key is None and not pd.api.types.is_numeric_dtype(t.iloc[:, 0]): key = t.columns[0]
    num = t.drop(columns=[key] if key else []).select_dtypes("number"); num = num[[c for c in num if str(c).lower() not in ("index", "hemisphere", "unnamed: 0")]]
    if key and (hc := next((low[k] for k in ("hemisphere", "hemi") if k in low), None)): t[key] = [r if canon(r)[0] else f"{str(h)[0]}_{r}" for h, r in zip(t[hc], t[key])]
    if num.shape[0] == num.shape[1] and len(num) > 1:
        m = num.to_numpy()
        if not (np.isin(m, (0, 1)).all() and np.array_equal(m, m.T)): raise SystemExit(f"{path}: a square matrix must be 0/1 and symmetric to count connections. Otherwise give one value per region.")
        num = pd.DataFrame({"Degree": m.sum(1)})
    if not num.shape[1]: raise SystemExit(f"{path}: no numeric columns")
    res = np.full((n + 32, num.shape[1]), np.nan)
    if key: where = match(at, t[key])
    elif at.name.lower() == "glasser": raise SystemExit(f"{path}: Glasser files come both left-first and right-first, so add a region column with names such as L_V1")
    elif len(num) in (n, n + 32): where = np.arange(len(num)); print(f"no region names in {path}: assuming rows are in {at.name} order, starting {at.names[:2]}")
    else: raise SystemExit(f"{path}: {len(num)} rows without names, but {at.name} has {n} regions")
    res[where] = num.to_numpy(float); miss = int(np.isnan(res[:n]).all(1).sum())
    if miss: print(f"note: {miss} of {n} cortical regions have no value and are drawn grey")
    return [str(c) for c in num.columns], res
def paint(at, v):
    """Region values or colours -> {hemi: per-vertex}, NaN outside the parcels."""
    v = np.asarray(v, float)[:len(at.names)]; v = np.concatenate([np.full((1, *v.shape[1:]), np.nan), v]); return {h: v[at.lab[h]] for h in at.lab}

# ---- 3D
BORDER = 26
def _borders(x, f, lab, smooth):
    """Outlines as line segments through the triangles that straddle two or three labels."""
    import pyvista as pv
    t = f[(lab[f] != lab[f][:, :1]).any(1)]; L = lab[t]; e = np.stack([t, np.roll(t, -1, 1)], 2)
    cross = L != np.roll(L, -1, 1); key, inv = np.unique(np.sort(e[cross], 1), axis=0, return_inverse=True)
    node = np.full(t.shape, -1); node[cross] = inv.ravel(); two = cross.sum(1) == 2
    seg = [node[two][cross[two]].reshape(-1, 2)]; three = np.where(~two)[0]; hub = len(key) + np.arange(len(three))
    seg += [np.c_[node[three, j], hub] for j in range(3)]; seg = np.vstack(seg)
    p = np.vstack([x[key].mean(1), x[t[three]].mean(1)]); q = p.copy(); cnt = np.bincount(seg.ravel(), minlength=len(p))[:, None]
    for _ in range(smooth):  # smooth away the mesh's zigzag
        s = np.zeros_like(q); np.add.at(s, seg[:, 0], q[seg[:, 1]]); np.add.at(s, seg[:, 1], q[seg[:, 0]]); q = .5 * q + .5 * s / cnt
    return pv.PolyData(q, lines=np.c_[np.full(len(seg), 2), seg].ravel())
_surf, _nuc, _edge, _wall = {}, [], {}, {}
def open_wall(h):
    """Medial wall in either fsaverage or fsLR, so data from both end in one clean outline."""
    if h not in _wall:
        v = np.ones(32492)
        for s, _, bm in nib.load(glasser()).header.get_axis(1).iter_structures():
            if s == dict((a, c) for a, _, c in HEMI)[h]: v[bm.vertex] = 0
        _wall[h] = surface(h)[2] | (resample(v, h, True) > 0)
    return _wall[h]
def surface(h):
    """(inflated mesh, faces, medial wall)"""
    import pyvista as pv
    if h in _surf: return _surf[h]
    w = nib.load(A / f"{h}.white.gii"); f = w.darrays[1].data
    # The HCP "very inflated" group surface, the brain shape in these papers, carried over to the finer fsaverage mesh.
    x = resample(nib.load(A / f"{h}.vinfl.gii").darrays[0].data.astype(float), h)
    mesh = pv.PolyData(x, np.c_[np.full(len(f), 3), f].ravel()).smooth_taubin(n_iter=20, pass_band=.1)
    wall = nib.freesurfer.read_annot(A / f"{h}.annot")[0] <= 0
    _surf[h] = mesh, f, wall; return _surf[h]
def nuclei():
    """Tian S2 nuclei as smooth meshes: 16 right, then 16 left."""
    import pyvista as pv
    if _nuc: return _nuc
    img = nib.load(A / "tian_s2.nii.gz"); lab = np.asarray(img.dataobj).round().astype(int)
    for k in range(1, 33):
        g = pv.ImageData(dimensions=lab.shape); g["z"] = gaussian_filter((lab == k).astype(float), 1.2).ravel("F")
        m = g.contour([.6], scalars="z").smooth_taubin(n_iter=40, pass_band=.05)
        m.points = nib.affines.apply_affine(img.affine, m.points); _nuc.append(m)
    assert all(m.center[0] > 0 for m in _nuc[:16]) and all(m.center[0] < 0 for m in _nuc[16:])
    return _nuc
def turned(h):
    """One hemisphere's nuclei, turned so a medial view shows them medially, from slightly in front and below. Returns (meshes, width)."""
    import pyvista as pv
    s = 1 if h == "lh" else -1; d = np.array([s, .5, -.9]); d /= np.linalg.norm(d)
    r = np.cross(-d, [0, 0, 1]); r /= np.linalg.norm(r); u = np.cross(r, -d); t = -np.radians(16) * s
    r, u = np.cos(t) * r - np.sin(t) * u, np.sin(t) * r + np.cos(t) * u
    M = np.outer([s, 0, 0], d) + np.outer([0, s, 0], r) + np.outer([0, 0, 1], u)
    assert np.isclose(np.linalg.det(M), 1)  # a rotation, never a mirror image
    g = [nuclei()[i].copy() for i in (range(16, 32) if h == "lh" else range(16))]
    for q in g: q.points = q.points @ M.T
    b = np.array(pv.merge(g).bounds); c = (b[::2] + b[1::2]) / 2
    for q in g: q.points = q.points - c
    return g, b[3] - b[2]
def shot(items, d, size, scale=None):
    """One light near the viewer and little ambient, so the brain darkens toward its edges and folds stay visible."""
    import pyvista as pv
    pl = pv.Plotter(off_screen=True, window_size=size, lighting="none"); pl.set_background("white"); pl.enable_anti_aliasing("ssaa")
    for m, c in items:
        if isinstance(c, str) and c == "line": pl.add_mesh(m, color="black", line_width=BORDER, lighting=False); continue
        kw = dict(color=c) if c is not None else dict(scalars="rgb", rgb=True)
        pl.add_mesh(m.compute_normals(split_vertices=False, cell_normals=False), smooth_shading=True, ambient=.1, diffuse=.95, specular=0, **kw)
    b = pv.merge([m for m, _ in items]); cen = np.array(b.center); d = np.array(d, float)
    pl.camera_position = [cen + 600 * d, cen, (0, 0, 1)]; pl.enable_parallel_projection()
    pl.add_light(pv.Light(position=cen + 600 * d + [0, 0, 110], focal_point=cen, intensity=1.05))
    pl.camera.parallel_scale = scale or .52 * (b.bounds[5] - b.bounds[4]); pl.reset_camera_clipping_range()
    im = pl.screenshot(return_img=True); pl.close(); return im, cen
def trim(im):
    m = (im < 250).any(2); r, c = np.where(m.any(1))[0], np.where(m.any(0))[0]; return im[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
def brain(h, view, rgb, edges=None, sub=None, smooth=8, wall_color=WALL):
    """rgb: {hemi: vertices x 3}, NaN = no data (light grey on cortex, wall_color on the medial wall). edges: {hemi: labels to outline}.
    sub: 32 colours in Tian S2 order, drawn in the medial-wall opening and turned to face the viewer."""
    mesh, f, wall = surface(h); c = np.array(rgb[h], float); gone = np.isnan(c[:, 0]); bare = gone & open_wall(h); c[gone] = to_rgb(NONE); c[bare] = to_rgb(wall_color)
    m = mesh.copy(); m["rgb"] = (c * 255).astype(np.uint8); inward = 1 if h == "lh" else -1; items = [(m, None)]
    lab = np.where(bare, -1, edges[h] if edges is not None else 0)
    if BORDER and len(np.unique(lab)) > 1:
        k = (h, lab.tobytes(), smooth)
        if k not in _edge: _edge[k] = _borders(np.asarray(mesh.points), f, lab, smooth)
        line = _edge[k].copy(); line.points = line.points + [(inward if view == "med" else -inward) * .6, 0, 0]; items.append((line, "line"))  # lift toward the viewer
    if view == "med" and sub is not None:
        w = mesh.points[wall]; mid, span = (w.min(0) + w.max(0)) / 2, np.ptp(w[:, 1]); g, gw = turned(h); k = .68 * span / gw
        for i, q in zip(range(16, 32) if h == "lh" else range(16), g): q.points = q.points * k + [inward * 120, mid[1], mid[2] + 1]; items.append((q, tuple(sub[i])))
    return trim(shot(items, (inward if view == "med" else -inward, 0, 0), [1800, 1100])[0])

# ---- page
VIEWS = (("lh", "lat"), ("rh", "lat"), ("lh", "med"), ("rh", "med"))
def page(panels, out, ncol=None, stamp=None, dpi=300):
    """Lettered panels, each a two-by-two block of brains. Each panel: title, rgb, edges, sub, smooth, and either
    bar=(cmap, low, high, label) for a scale underneath or legend={name: colour}."""
    fonts(); n = len(panels); ncol = ncol or min(n, 2); nrow = -(-n // ncol); w, bh = 4.5, 3.35
    rows = [max([1, *(-(-len(p.get("legend") or ()) // 3) for p in panels[i * ncol:(i + 1) * ncol])]) for i in range(nrow)]
    hs = [.5 + bh + max(.75, .2 + .27 * k) + .15 for k in rows]; H = sum(hs) + (.3 if stamp else 0); f = plt.figure(figsize=(w * ncol, H))
    for i, p in enumerate(panels):
        r, c = divmod(i, ncol); x0, top = c * w, H - sum(hs[:r])
        def at(x, y, a, b): return [(x0 + x) / (w * ncol), (top - y - b) / H, a / (w * ncol), b / H]
        def txt(x, y, t, **k): f.text((x0 + x) / (w * ncol), (top - y) / H, t, va="center", **k)
        if n > 1: txt(.12, .24, chr(97 + i), size=17, weight="bold")
        txt(w / 2, .26, p["title"], size=13, ha="center")
        for j, (h, v) in enumerate(VIEWS):
            ax = f.add_axes(at(.2 + (j % 2) * 2.08, .48 + (j // 2) * 1.62, 2.02, 1.56)); ax.imshow(brain(h, v, p["rgb"], p.get("edges"), p.get("sub"), p.get("smooth", 8)), interpolation="antialiased"); ax.axis("off")
        y = .5 + bh
        if p.get("bar"):
            cm, lo, hi, label = p["bar"]; ax = f.add_axes(at(w / 2 - .95, y + .02, 1.9, .17)); ax.imshow(np.linspace(0, 1, 256)[None], aspect="auto", cmap=cm); ax.set_xticks([]); ax.set_yticks([])
            num = lambda q: (f"{q:.0f}" if q == round(q) else f"{q:.2f}" if max(abs(lo), abs(hi)) >= .1 else f"{q:.2g}").replace("-", "\u2212")
            txt(w / 2 - 1.02, y + .105, num(lo), size=11, ha="right"); txt(w / 2 + 1.02, y + .105, num(hi), size=11); txt(w / 2, y + .37, label, size=11, ha="center")
        leg = list((p.get("legend") or {}).items()); k = -(-len(leg) // 3)
        for q, (name, col) in enumerate(leg):
            x, yy = .35 + (q // k) * 1.38, y + .1 + .27 * (q % k); f.add_artist(plt.Line2D([(x0 + x) / (w * ncol)], [(top - yy) / H], marker="o", ms=10, mfc=col, mec="k", mew=1.3)); txt(x + .15, yy + .005, name, size=min(10.5, 10.5 * 15 / max(len(str(z)) for z, _ in leg)))
    if stamp: f.text(.5, .13 / H, stamp, size=11, color="crimson", weight="bold", ha="center", va="center")
    f.savefig(out, dpi=dpi, facecolor="white"); plt.close(f); print("wrote", out)
