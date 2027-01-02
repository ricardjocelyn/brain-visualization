"""template_matching.py: individual networks by template matching, the way ReproTM does it, in a form that fits in a laptop's memory.

Method: Hermosillo et al. 2024, Nature Neuroscience (10.1038/s41593-024-01596-5), as implemented in ReproTM by Kate J. Godfrey
(https://github.com/KateJGodfrey/ReproTM). The network templates and the table of neighboring points are downloaded from that repository.
The code here is written for this demo and covers the cortex only (ReproTM's --surface_only). ReproTM itself needs the full point-by-point
matrix (a .dconn.nii of 30 GB or more) and a computer with about 120 GB of memory. This version computes the matrix in blocks and never stores it.

python template_matching.py WORKDIR OUT.dscalar.nii CLEANED.dtseries.nii [more sessions ...]"""
import pathlib, sys
import numpy as np
from lab import fetch
REPRO = "https://raw.githubusercontent.com/KateJGodfrey/ReproTM/bf0d0c6f93828d5cfa52af83b26c7eb81ba3f50e/code"
CORTEX, LEFT = 59412, 29696                     # cortical points in fsLR 91k files, and how many of them are in the left hemisphere
NAMES = {1: "DMN", 2: "Vis", 3: "FP", 5: "DAN", 7: "VAN", 8: "Sal", 9: "AMN", 10: "SMd", 11: "SMl", 12: "Aud", 13: "Tpole", 14: "MTL", 15: "PMN", 16: "PON", 18: "SCAN"}

def load_templates(work):
    """ReproTM's 15 network templates: 59,412 points x 18 columns (4, 6 and 17 are unused), z-scored connectivity of each network."""
    from scipy.io import loadmat
    return loadmat(fetch(f"{REPRO}/ReproTM/support_files/templates/tpl-ABCC2026-a3-9to16_space-fsLR_den-91k_desc-seedmap_stat-zscored.mat", pathlib.Path(work, "reprotm", "templates.mat")))["seed_matrix"][:CORTEX]

def similarity(x, templates, threshold, rows=None, step=1, block=2000):
    """eta squared between every point's connectivity and every template (points x 18).
    x: points x volumes. Connectivity is z-scored separately within and between hemispheres, as in ReproTM. Only the part of the brain where the
    template is above `threshold` is compared. step=4 compares at every 4th point, which is faster and changes few labels."""
    x = x - x.mean(1, keepdims=True); x = (x / np.linalg.norm(x, axis=1, keepdims=True)).astype("float32"); rows = np.arange(len(x)) if rows is None else rows
    half = [slice(0, LEFT), slice(LEFT, CORTEX)]; total = [x[h].sum(0, dtype=float) for h in half]; gram = [(x[h].T @ x[h]).astype(float) for h in half]; size = [LEFT, CORTEX - LEFT]
    mean = np.array([[total[a] @ total[b] / (size[a] * size[b]) for b in (0, 1)] for a in (0, 1)])            # mean and spread of each block of the
    sd = np.sqrt([[(gram[a] * gram[b]).sum() / (size[a] * size[b]) - mean[a, b] ** 2 for b in (0, 1)] for a in (0, 1)])  # matrix, without building it
    col = np.arange(0, CORTEX, step); side = (col >= LEFT).astype(int); target = x[col].T
    use = np.array([k - 1 for k in NAMES]); T = np.nan_to_num(templates[col][:, use], nan=-np.inf); mask = (T > threshold).astype("float32"); T = np.where(mask > 0, T, 0).astype("float32")
    n, t1, t2 = mask.sum(0), T.sum(0, dtype=float), (T.astype(float) ** 2).sum(0); eta = np.full((len(rows), 18), np.nan)
    for a in range(0, len(rows), block):
        r = rows[a:a + block]; h = (r >= LEFT).astype(int); z = ((x[r] @ target - mean[h][:, side]) / sd[h][:, side]).astype("float32")
        c1, c2, tc = z @ mask, (z ** 2) @ mask, z @ T
        within = (t2 + c2 - 2 * tc) / 2; grand = (t1 + c1) / (2 * n); eta[a:a + block, use] = 1 - within / (t2 + c2 - 2 * n * grand ** 2)
    return eta

def clean_up(label, work, smallest=30):
    """Islands of fewer than 30 points take the most common label around them."""
    from scipy.io import loadmat; from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    near = loadmat(fetch(f"{REPRO}/minsize/support_files/node_neighbors_59412.mat", pathlib.Path(work, "reprotm", "neighbors.mat")))["neighbors"][:, 1:].astype(float)
    i, k = np.where((near > 0) & (near <= CORTEX)); j = near[i, k].astype(int) - 1; out = label.copy()
    for net in np.unique(label):
        e = (label[i] == net) & (label[j] == net); _, piece = connected_components(coo_matrix((np.ones(e.sum()), (i[e], j[e])), (CORTEX, CORTEX)), directed=False)
        piece = np.where(label == net, piece, -1); count = np.bincount(piece[piece >= 0])
        for p in np.where((count > 0) & (count < smallest))[0]:
            inside = piece == p; edge = np.unique(j[inside[i] & ~inside[j]])
            if len(edge): out[inside] = np.bincount(out[edge]).argmax()
    return out

def template_matching(x, work, step=1, refine=True, islands=True):
    """One network number per cortical point, from cleaned data (59,412 points x volumes)."""
    T = load_templates(work); label = np.nanargmax(similarity(x, T, 1, step=step), axis=1) + 1                 # the best match wins
    if refine:                                                                                               # a stricter second look at the motor strip
        motor = np.where(np.isin(label, (10, 11, 18)))[0]; label[motor] = np.nanargmax(similarity(x, T, 3, motor, step), axis=1) + 1
    return clean_up(label, work) if islands else label

if __name__ == "__main__":
    import nibabel as nib
    if len(sys.argv) < 4: raise SystemExit(__doc__)
    runs = []
    for f in sys.argv[3:]:
        im = nib.load(f); y = np.asarray(im.dataobj, "float32")[:, :CORTEX].T; runs.append((y - y.mean(1, keepdims=True)) / (y.std(1, keepdims=True) + 1e-6))
    label = template_matching(np.hstack(runs), sys.argv[1]); ax = im.header.get_axis(1)[:CORTEX]
    nib.Cifti2Image(label[None].astype("float32"), (nib.cifti2.ScalarAxis(["template matching"]), ax)).to_filename(sys.argv[2]); print("wrote", sys.argv[2])
