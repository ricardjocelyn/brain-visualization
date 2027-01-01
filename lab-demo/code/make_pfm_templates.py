"""make_pfm_templates.py OUT.npz: how pfm_templates.npz was made. Takes a few minutes and about 1 GB of disk at a time.

For nine Midnight Scan Club participants (MSC02 to MSC10; MSC01 is left out because the notebook maps that person), average the
connectivity map of each network in their published individual maps, over the first four rest sessions, then over people.
The top 5% of cortical points form each network's template. MSC data: Gordon et al. 2017, OpenNeuro ds000224, CC0."""
import os, sys, tempfile, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from lab import old_cifti
B = "https://s3.amazonaws.com/openneuro.org/ds000224/derivatives/surface_pipeline"; CORTEX = 59412
def read(url):
    with tempfile.TemporaryDirectory() as t:
        f = os.path.join(t, "x.nii"); urllib.request.urlretrieve(url, f)
        return old_cifti(f)[:CORTEX].copy()
acc, n = np.zeros((17, CORTEX)), np.zeros(17)
for s in [f"sub-MSC{i:02d}" for i in range(2, 11)]:
    lab = read(f"{B}/{s}/cifti_networks/{s}_networks.dscalar.nii"); one = np.zeros((17, CORTEX)); used = 0
    def session(k):
        f = f"{B}/{s}/processed_restingstate_timecourses/ses-func{k:02d}/cifti/{s}_ses-func{k:02d}_task-rest_bold_32k_fsLR"
        return read(f + ".dtseries.nii")[:, np.loadtxt(urllib.request.urlopen(f + "_tmask.txt")) > 0]
    with ThreadPoolExecutor(4) as ex: sessions = list(ex.map(session, range(1, 5)))
    for x in sessions:
        if x.shape[1] < 100: continue
        x = x - x.mean(1, keepdims=True); x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-9
        for j in range(17):
            if (lab == j + 1).sum() > 30: one[j] += x @ x[lab == j + 1].mean(0) * x.shape[1]  # mean correlation with the network's points
        used += x.shape[1]
    for j in range(17):
        if (lab == j + 1).sum() > 30: acc[j] += one[j] / used; n[j] += 1
    print(s, "frames kept", int(used), flush=True)
m = acc / n[:, None]; top = m >= np.quantile(m, .95, axis=1, keepdims=True)
np.savez_compressed(sys.argv[1], templates=np.packbits(top, axis=1), people=n); print("people per network", n)
