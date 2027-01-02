# Lab demo: from open fMRI data to brain figures

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ricardjocelyn/brain-visualization/blob/main/lab-demo/brain_figures_demo.ipynb)

A teaching notebook that starts from public scans on OpenNeuro and ends with network heatmaps, brain maps and gradients, the two-sided group figure in the style of Ricard et al. 2024 (Figure 1), one person's own network map, and soft parcellation with DiFuMo 256.

It teaches the method and does not reproduce the paper's results: preprocessing is a light version, and the sample is not identical.

## Run it

- **Colab:** open the badge above and run the cells in order. Nothing to install.
- **Your own computer or cluster** (use this for protected data). Python 3.11 to 3.13; on Linux without a display, also install `xvfb`.

  ```bash
  git clone https://github.com/ricardjocelyn/brain-visualization.git
  cd brain-visualization/lab-demo
  python -m venv env && source env/bin/activate
  pip install jupyterlab -r requirements.txt
  jupyter lab brain_figures_demo.ipynb
  ```

## What is here

| Path | What it is |
|---|---|
| `brain_figures_demo.ipynb` | The notebook, with its output saved |
| `code/prep.py` | Light preprocessing: raw T1w and BOLD to 432 region time series and 256 DiFuMo component signals |
| `code/brain_map.py`, `heatmap.py`, `paper_figure.py`, `pfm_map.py`, `soft_map.py` | One script per figure type; options are listed at the top of each |
| `code/brainviz.py`, `prepare.py`, `lab.py` | Code they share |
| `data/sudmex_timeseries.npz` | Region time series and nuisance signals made from SUDMEX CONN with `prep.py` |
| `data/sudmex_difumo256.npz` | DiFuMo 256 component signals for the same people, also from `prep.py` |
| `data/pfm_templates.npz` | Network templates from nine Midnight Scan Club participants, made with `code/make_pfm_templates.py` |

To remake the time series: `python code/prep.py work out sub-001 sub-002 ...` writes one file per person.

## Data

SUDMEX CONN ([ds003346](https://openneuro.org/datasets/ds003346), Angeles-Valdez et al. 2022) and the Midnight Scan Club ([ds000224](https://openneuro.org/datasets/ds000224), Gordon et al. 2017), both CC0 on OpenNeuro. Please cite them, and [Ricard et al. 2024](https://doi.org/10.1038/s42003-024-06836-9) (with its [2025 correction](https://doi.org/10.1038/s42003-025-07723-7)), if you use this.
