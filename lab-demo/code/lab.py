"""lab.py: small helpers for the demo notebook: downloads, and calling the figure scripts."""
import os, pathlib, shutil, subprocess, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
CODE = pathlib.Path(__file__).resolve().parent
WORK = pathlib.Path("work").resolve()   # downloads and atlases
OUT = pathlib.Path("figures").resolve() # everything you make
OPENNEURO = "https://s3.amazonaws.com/openneuro.org"

def fetch(url, path):
    """Download once; later calls reuse the file."""
    path = pathlib.Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True); part = path.with_name(path.name + ".part")
        urllib.request.urlretrieve(url, part); part.rename(path)
    return path

def brains():
    """Public surfaces and atlases that the figure scripts draw on."""
    A = WORK / "atlas"; tian = "https://raw.githubusercontent.com/yetianmed/subcortex/master/Group-Parcellation/3T/Subcortex-Only/Tian_Subcortex_S2_3T"
    cbig = "https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/FreeSurfer5.3/fsaverage/label"
    tf = "https://templateflow.s3.amazonaws.com"; jobs = [(f"{tian}_1mm.nii.gz", A / "tian_s2.nii.gz"), (f"{tian}_label.txt", A / "tian_s2.txt")]
    for h, H in (("lh", "L"), ("rh", "R")):
        jobs += [(f"{cbig}/{h}.Schaefer2018_400Parcels_17Networks_order.annot", A / f"{h}.annot"),
                 (f"{tf}/tpl-fsaverage/tpl-fsaverage_hemi-{H}_den-164k_white.surf.gii", A / f"{h}.white.gii"),
                 (f"{tf}/tpl-fsaverage/tpl-fsaverage_hemi-{H}_den-164k_desc-std_sphere.surf.gii", A / f"{h}.sphere.gii"),
                 (f"{tf}/tpl-fsLR/tpl-fsLR_den-32k_hemi-{H}_veryinflated.surf.gii", A / f"{h}.vinfl.gii"),
                 (f"{tf}/tpl-fsLR/tpl-fsLR_space-fsaverage_hemi-{H}_den-32k_sphere.surf.gii", A / f"{h}.fslr32k.gii")]
    with ThreadPoolExecutor(6) as ex: list(ex.map(lambda j: fetch(*j), jobs))
    OUT.mkdir(exist_ok=True)

def old_cifti(path):
    """Midnight Scan Club rest files are in the old CIFTI-1 format, which nibabel's CIFTI reader refuses. CIFTI-1 stores each point's
    whole time series together, so the values must be unpacked in that order, or every map comes out scrambled. Returns points x frames."""
    import nibabel as nib, numpy as np
    x = np.squeeze(np.asarray(nib.Nifti2Image.from_filename(str(path)).dataobj)); return x.ravel("F").reshape(x.shape)

def draw(script, *args, show=None, width=1000):
    """Run one of the figure scripts in code/ and show the picture it writes. Extra arguments go straight to the script."""
    from IPython.display import Image, display
    cmd = [sys.executable, str(CODE / script), str(WORK), *map(str, args)]
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY") and shutil.which("xvfb-run"): cmd = ["xvfb-run", "-a", *cmd]
    r = subprocess.run(cmd, capture_output=True, text=True); print(r.stdout.strip())
    if r.returncode: raise RuntimeError(f"{script} stopped: {r.stderr.strip()[-1500:]}")
    pic = pathlib.Path(show or args[0]); display(Image(filename=str(_small(pic, width * 2)), width=width))

def _small(pic, width):
    """A lighter copy for the notebook; the full-resolution file stays in figures/."""
    from PIL import Image
    im = Image.open(pic).convert("RGB"); im.thumbnail((width, 10000)); p = (WORK / "preview" / pic.name).with_suffix(".jpg"); p.parent.mkdir(parents=True, exist_ok=True); im.save(p, quality=90, subsampling=0); return p
