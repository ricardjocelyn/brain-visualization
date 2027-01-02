"""prep.py: a light fMRI preprocessing route that runs on a laptop or a free Colab session.

Raw T1w + raw BOLD in, one time series per brain region + nuisance signals out. For teaching and pilots: no slice-timing
or susceptibility-distortion correction, and the registration is a fast one. For a paper, use fMRIPrep and XCP-D instead;
every later step of the notebook takes their output too.

Command line:  python prep.py WORKDIR OUTDIR sub-001 [sub-002 ...]
"""
import os, pathlib, sys, tempfile, time, urllib.request
import numpy as np, nibabel as nib, pandas as pd

S3 = "https://s3.amazonaws.com/openneuro.org"
TF = "https://templateflow.s3.amazonaws.com/tpl-MNI152NLin6Asym/tpl-MNI152NLin6Asym_res-02_"
CBIG = "https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/MNI/"
TEMPLATE = {"t1.nii.gz": TF + "T1w.nii.gz", "mask.nii.gz": TF + "desc-brain_mask.nii.gz", "tissue.nii.gz": TF + "atlas-HOSPA_probseg.nii.gz",
            "schaefer.nii.gz": CBIG + "Schaefer2018_400Parcels_17Networks_order_FSLMNI152_2mm.nii.gz",
            "tian.nii.gz": "https://raw.githubusercontent.com/yetianmed/subcortex/master/Group-Parcellation/3T/Subcortex-Only/Tian_Subcortex_S2_3T_1mm.nii.gz"}
DROP = 5  # first volumes, before the signal settles

def fetch(url, path):
    path = pathlib.Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True); part = path.with_name(path.name + ".part")
        urllib.request.urlretrieve(url, part); part.rename(path)
    return path

def templates(work):
    import ants
    d = {k: ants.image_read(str(fetch(u, pathlib.Path(work, "mni", k)))) for k, u in TEMPLATE.items()}
    # One atlas image: 1-400 Schaefer cortex, 401-432 Tian S2 subcortex. The same order as the connectivity matrices in Ricard et al.
    tian = ants.resample_image_to_target(d["tian.nii.gz"], d["schaefer.nii.gz"], interp_type="nearestNeighbor").numpy()
    cort = d["schaefer.nii.gz"].numpy(); d["atlas"] = d["schaefer.nii.gz"].new_image_like(np.where(tian > 0, tian + 400, cort).astype("float32"))
    p = d["tissue.nii.gz"].numpy(); p = p / max(p.max(), 1)  # Harvard-Oxford: 0/11 left/right white matter, 2/13 left/right lateral ventricle
    t = d["t1.nii.gz"]; d["wm"] = t.new_image_like((p[..., [0, 11]].max(-1) > .95).astype("float32")); d["csf"] = t.new_image_like((p[..., [2, 13]].max(-1) > .6).astype("float32"))
    return d

def framewise_displacement(motion, radius=50):
    """Power et al. 2012: summed absolute head movement between volumes, in mm. motion = 3 rotations (rad), 3 translations (mm)."""
    d = np.abs(np.diff(motion, axis=0, prepend=motion[:1])); return d[:, :3].sum(1) * radius + d[:, 3:].sum(1)

def realign(data, axes, passes=6):
    """Rigid head motion correction by least squares, the idea behind SPM's realign. data: x, y, z, time. axes: voxel-to-mm matrix.
    Returns the realigned data and, per volume, 3 rotations (rad) and 3 translations (mm)."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    ref = gaussian_filter(np.median(data[..., ::10], -1), 1); shape = ref.shape; inv = np.linalg.inv(axes)
    grid = np.indices(shape).reshape(3, -1); mm = axes @ grid; cen = axes @ ((np.array(shape) - 1) / 2); mm = mm - cen[:, None]
    pick = np.zeros(shape, bool); pick[2:-2:2, 2:-2:2, 2:-2] = True; pick &= ref > .3 * np.percentile(ref, 98); pick = pick.ravel()
    g = inv.T @ np.stack([x.ravel()[pick] for x in np.gradient(ref)]); P = mm[:, pick]; r = ref.ravel()[pick]
    J = np.c_[np.cross(P.T, g.T), g.T, -r]; solve = np.linalg.pinv(J)  # how intensity changes with each movement, plus overall brightness
    def rot(a):
        (cx, cy, cz), (sx, sy, sz) = np.cos(a), np.sin(a)
        return np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    where = lambda p, x: inv @ (rot(p[:3]) @ x + p[3:, None] + cen[:, None])
    out, par, p = np.empty(data.shape, "float32"), [], np.zeros(6)
    for t in range(data.shape[-1]):
        vol = gaussian_filter(data[..., t], 1)
        for _ in range(passes):
            step = solve @ (map_coordinates(vol, where(p, P), order=1, mode="nearest") - r); p = p - step[:6]
            if np.abs(step[:3]).max() < 1e-5 and np.abs(step[3:6]).max() < 1e-3: break
        par.append(p.copy()); out[..., t] = map_coordinates(data[..., t], where(p, mm), order=3, mode="nearest").reshape(shape)
    return out, np.array(par)

def preprocess(bold, t1, tpl, log=print):
    """Returns (region time series, nuisance table, objects for the quality check)."""
    import ants
    t0 = time.time(); say = lambda m: log(f"  {time.time() - t0:5.0f} s  {m}")
    b = ants.image_read(str(bold)); data = b.numpy()[..., DROP:]
    ref3 = ants.slice_image(b, axis=3, idx=DROP)
    # 1. Head motion: line every volume up with a reference, and keep the six movement numbers
    moved, par = realign(data, np.array(b.direction)[:3, :3] * np.array(b.spacing)[:3])
    mean = ref3.new_image_like(moved.mean(-1)); say("head motion corrected")
    # 2. Where is everything? BOLD to the person's T1, and T1 to the MNI template the atlases live in
    t1 = ants.n4_bias_field_correction(ants.resample_image(ants.reorient_image2(ants.image_read(str(t1)), "RAS"), (2, 2, 2)), shrink_factor=4, convergence={"iters": [30, 30, 20], "tol": 1e-6})
    n = ants.registration(tpl["t1.nii.gz"], t1, "antsRegistrationSyNQuick[s]"); say("T1 matched to the MNI template")
    brain = ants.apply_transforms(t1, tpl["mask.nii.gz"], n["invtransforms"], "nearestNeighbor", whichtoinvert=[True, False])
    mean_n4 = ants.n4_bias_field_correction(mean); bm = ants.get_mask(mean_n4, cleanup=2)
    r = ants.registration(t1 * brain, mean_n4 * bm, "Rigid")
    say("BOLD matched to the T1")
    back = lambda im, how: ants.apply_transforms(mean, im, r["fwdtransforms"][:1] + n["invtransforms"], how, whichtoinvert=[True, True, False])
    lab = back(tpl["atlas"], "genericLabel").numpy().round().astype(int); mask = back(tpl["mask.nii.gz"], "nearestNeighbor").numpy() > 0
    good = mask & (mean.numpy() > .25 * np.median(mean.numpy()[mask]))  # leave out voxels with no usable signal
    # 3. Average the voxels in each region, and the nuisance tissues
    X = moved[good]; L = lab[good]; size = np.bincount(L, minlength=433)[1:]
    ts = np.full((X.shape[1], 432), np.nan, "float32")
    percent = lambda v: 100 * (v.mean(0) / v.mean() - 1)  # average first, then percent change, so that dim voxels at the edge of the brain do not dominate
    for k in np.where(size > 0)[0]: ts[:, k] = percent(X[L == k + 1])
    tissue = {k: X[(back(tpl[k], "linear").numpy() > .8)[good]] for k in ("wm", "csf")}
    con = pd.DataFrame(par, columns=["rot_x", "rot_y", "rot_z", "trans_x", "trans_y", "trans_z"])
    con["white_matter"], con["csf"], con["global_signal"] = percent(tissue["wm"]), percent(tissue["csf"]) if len(tissue["csf"]) else 0., percent(X)
    con["framewise_displacement"] = framewise_displacement(par); say(f"{(size > 0).sum()} of 432 regions extracted")
    qc = dict(mean=mean, atlas=lab, mask=mask, size=size, t1=ants.apply_transforms(tpl["t1.nii.gz"], t1, n["fwdtransforms"]),
              bold_mni=ants.apply_transforms(tpl["t1.nii.gz"], mean, n["fwdtransforms"] + r["fwdtransforms"][:1]), n_wm=len(tissue["wm"]), n_csf=len(tissue["csf"]),
              moved=moved, to_mni=n["fwdtransforms"] + r["fwdtransforms"][:1])  # kept for soft_parcels
    return ts, con, qc

def difumo(work, n=256, mm=3):
    """DiFuMo soft atlas (Dadi et al. 2020): (maps as voxels x components, brain mask on a mm grid, table of component names)."""
    import ants
    url = f"https://templateflow.s3.amazonaws.com/tpl-MNI152NLin6Asym/tpl-MNI152NLin6Asym_{{}}atlas-DiFuMo_desc-{n}dimensions_probseg"
    W = pathlib.Path(work, "difumo"); names = pd.read_csv(fetch(url.format("") + ".tsv", W / f"{n}.tsv"), sep="\t"); small = W / f"maps_{n}_{mm}mm.npz"
    mask = ants.resample_image(ants.image_read(str(fetch(TEMPLATE["mask.nii.gz"], pathlib.Path(work, "mni", "mask.nii.gz")))), (mm,) * 3, interp_type=1)
    if not small.exists():  # shrink the large 2 mm file once
        big = nib.load(fetch(url.format("res-02_") + ".nii.gz", W / f"{n}.nii.gz")); inside = mask.numpy() > 0; maps = np.empty((inside.sum(), n), "float32"); d = np.asarray(big.dataobj, "float32")
        for k in range(n):
            one = nib.Nifti1Image(d[..., k], big.affine); one.header.set_xyzt_units("mm", "sec")
            maps[:, k] = ants.resample_image_to_target(ants.from_nibabel_nifti(one), mask, "linear").numpy()[inside]
        np.savez_compressed(small, maps=maps)
    return np.load(small)["maps"], mask, names

def soft_parcels(qc, maps, mask, least=.5):
    """One time series per soft component: (signals as volumes x components, share of each map that the scan covers).
    The maps overlap, so they are fitted together by least squares instead of averaged one by one: each volume is described as a
    weighted mix of all the maps, and the weights over time are the signals. Components with less than `least` of their map inside the scan are NaN."""
    import ants
    from scipy.ndimage import map_coordinates
    grid = mask.numpy() > 0; m = qc["mean"]; bold = qc["moved"]
    warp = lambda a: ants.apply_transforms(mask, m.new_image_like(a.astype("float32")), qc["to_mni"], "linear").numpy()[grid]
    at = np.array([warp(i) for i in np.indices(m.shape)]); inside = warp(np.ones(m.shape)) > .99   # where each MNI voxel sits in the scan
    X = np.zeros((bold.shape[-1], grid.sum()), "float32")
    for t in range(len(X)): X[t, inside] = map_coordinates(bold[..., t], at[:, inside], order=1)
    level = X.mean(0); seen = level > .25 * np.median(level[inside]); cover = (maps * seen[:, None]).sum(0) / maps.sum(0); keep = cover >= least
    Y = 100 * X[:, seen] / level[seen].mean(); M = (maps / maps.max(0))[seen][:, keep]   # percent of the brain's average signal; each map peaks at 1
    out = np.full((len(X), maps.shape[1]), np.nan, "float32"); out[:, keep] = np.linalg.lstsq(M, Y.T, rcond=None)[0].T
    return out, cover

if __name__ == "__main__":
    work, out = map(pathlib.Path, sys.argv[1:3]); out.mkdir(parents=True, exist_ok=True); tpl = templates(work); soft = difumo(work)[:2]
    for s in sys.argv[3:]:
        if (out / f"{s}.npz").exists(): continue
        try:
            with tempfile.TemporaryDirectory() as tmp:
                os.environ["TMPDIR"] = tmp; tempfile.tempdir = tmp
                f = [fetch(f"{S3}/ds003346/{s}/{k}", pathlib.Path(tmp, k.split("/")[1])) for k in (f"func/{s}_task-rest_bold.nii.gz", f"anat/{s}_T1w.nii.gz")]
                ts, con, qc = preprocess(*f, tpl, log=lambda m: None); sig, cover = soft_parcels(qc, *soft)
                mid = lambda im, k: np.rot90(im.numpy()[:, :, k])
                np.savez_compressed(out / f"{s}.npz", ts=ts, soft=sig, cover=cover, con=con.to_numpy("float32"), size=qc["size"], t1=mid(qc["t1"], 40).astype("float32"), bold=mid(qc["bold_mni"], 40).astype("float32"),
                                    sag=np.rot90(qc["bold_mni"].numpy()[45]).astype("float32"), n=[qc["n_wm"], qc["n_csf"]])
                print(s, ts.shape, "FD", round(con.framewise_displacement.mean(), 3), "missing", int((qc["size"] == 0).sum()), qc["n_wm"], qc["n_csf"], flush=True)
        except Exception as e: print(s, "FAILED", repr(e)[:300], flush=True)
        finally: tempfile.tempdir = None
