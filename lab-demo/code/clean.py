"""clean.py: from fMRIPrep output to data you can correlate. fMRIPrep corrects and aligns a scan but does not remove noise. This does, for the cortex.

python clean.py WORKDIR BOLD.dtseries.nii CONFOUNDS.tsv OUT.dtseries.nii [--tr 2.2] [--fd 0.3] [--no-global] [--smooth 2.55]
BOLD is *_space-fsLR_den-91k_bold.dtseries.nii (run fMRIPrep with --cifti-output 91k). CONFOUNDS is *_desc-confounds_timeseries.tsv."""
import argparse, functools, pathlib
import numpy as np, pandas as pd, nibabel as nib
from lab import fetch
CORTEX = 59412

def regressors(confounds, use_global=True):
    """24 motion terms (6 estimates, their changes, and the squares of both) plus white matter, fluid and whole-brain signal."""
    move = [f"{k}_{a}" for k in ("trans", "rot") for a in "xyz"]
    cols = [m + s for m in move for s in ("", "_derivative1", "_power2", "_derivative1_power2")] + ["white_matter", "csf"] + ["global_signal"] * use_global
    return confounds[cols].fillna(0).to_numpy(float)

def clean(y, confounds, tr, fd=0.3, band=(0.009, 0.08), use_global=True):
    """y: points x volumes. Returns the cleaned signal at the volumes worth keeping, and which volumes those are."""
    from scipy.signal import butter, sosfiltfilt
    unsteady = confounds.filter(regex="^non_steady_state").to_numpy().any(1); keep = ~unsteady & (confounds.framewise_displacement.fillna(0).to_numpy() <= fd)   # 1. flag moving volumes
    t = np.arange(len(keep)); good = np.where(keep)[0]; sos = butter(2, band, "bandpass", fs=1 / tr, output="sos")
    def prepare(v):                                                                              # v: volumes x signals
        line = np.c_[np.ones(len(t)), t / len(t)]; v = v - line @ np.linalg.lstsq(line[keep], v[keep], rcond=None)[0]              # 2. mean and slow trend
        k = np.clip(np.searchsorted(good, t), 1, len(good) - 1); a, b = good[k - 1], good[k]; w = np.clip((t - a) / (b - a), 0, 1)[:, None]
        v = v[a] * (1 - w) + v[b] * w                                                            # 3. bridge the flagged volumes, so they don't spread
        return sosfiltfilt(sos, v, axis=0)                                                       # 4. keep slow fluctuations only
    data, noise = prepare(y.T.astype(float)), prepare(regressors(confounds, use_global)); noise /= noise.std(0) + 1e-12; noise = np.c_[noise, np.ones(len(t))]
    data -= noise @ np.linalg.lstsq(noise[keep], data[keep], rcond=None)[0]                      # 5. remove what motion and noise signals explain
    return data[keep].T.astype("float32"), keep                                                  # 6. drop the flagged volumes

@functools.lru_cache
def _smoother(work, sigma, steps=4):
    """Heat spreading along the cortical sheet for the right time equals a Gaussian of this sigma (mm)."""
    from scipy.sparse import coo_matrix, diags; from scipy.sparse.linalg import splu
    import lab; index = lab.cortex_index(); out = []
    for h, H in enumerate("LR"):
        g = nib.load(fetch(f"https://templateflow.s3.amazonaws.com/tpl-fsLR/tpl-fsLR_den-32k_hemi-{H}_midthickness.surf.gii", pathlib.Path(work, "atlas", f"{H}.mid.gii"))); p, f = (d.data for d in g.darrays[:2])
        ids = index[(index >= 32492) == bool(h)] - 32492 * h; new = np.full(len(p), -1); new[ids] = np.arange(len(ids)); f = new[f]; f = f[(f >= 0).all(1)]; p = p[ids].astype(float); n = len(ids)
        K = coo_matrix((n, n)).tocsr(); area = np.zeros(n)
        for a in range(3):
            i, j, k = f[:, a], f[:, (a + 1) % 3], f[:, (a + 2) % 3]; u, v = p[i] - p[k], p[j] - p[k]; cross = np.linalg.norm(np.cross(u, v), axis=1); w = (u * v).sum(1) / cross / 2
            K = K + coo_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), (n, n)).tocsr(); np.add.at(area, i, cross / 6)
        area = np.maximum(area, 1e-3); M = diags(area); L = diags(np.asarray(K.sum(1)).ravel()) - K; out.append((splu((M + sigma ** 2 / 2 / steps * L).tocsc()), area))
    return out, steps

def smooth(x, work, sigma=2.55):
    """Smooth along the surface, never across a fold. x: 59,412 cortical points x volumes. sigma 2.55 mm is the same as 6 mm FWHM."""
    solvers, steps = _smoother(str(work), sigma); x = x.astype(float); a = 0
    for lu, area in solvers:
        part = x[a:a + len(area)]
        for _ in range(steps): part = lu.solve(area[:, None] * part)
        x[a:a + len(area)] = part; a += len(area)
    return x.astype("float32")

def session(work, bold, confounds, tr=None, fd=0.3, use_global=True, sigma=2.55):
    """Cleaned, smoothed cortex of one session: (points x kept volumes, which volumes were kept)."""
    im = nib.load(bold); ax = im.header.get_axis(0); y = np.asarray(im.dataobj, "float32")[:, :CORTEX].T; table = pd.read_csv(confounds, sep="\t")
    if y.shape[1] != len(table): raise SystemExit(f"{y.shape[1]} volumes but {len(table)} rows of confounds: are these from the same run?")
    y, keep = clean(y, table, tr or ax.step, fd, use_global=use_global); return (smooth(y, work, sigma) if sigma else y), keep

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); [p.add_argument(k) for k in ("work", "bold", "confounds", "out")]
    p.add_argument("--tr", type=float); p.add_argument("--fd", type=float, default=.3); p.add_argument("--no-global", action="store_true"); p.add_argument("--smooth", type=float, default=2.55); a = p.parse_args()
    y, keep = session(a.work, a.bold, a.confounds, a.tr, a.fd, not a.no_global, a.smooth); im = nib.load(a.bold); t = im.header.get_axis(0); tr = a.tr or t.step
    nib.Cifti2Image(y.T, (nib.cifti2.SeriesAxis(0, tr, y.shape[1]), im.header.get_axis(1)[:CORTEX])).to_filename(a.out); print(f"kept {keep.sum()} of {len(keep)} volumes ({keep.sum() * tr / 60:.0f} minutes); wrote {a.out}")
