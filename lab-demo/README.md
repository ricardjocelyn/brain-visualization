# Ways to visualize brain data: a lab demo

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ricardjocelyn/brain-visualization/blob/main/lab-demo/brain_figures_demo.ipynb)

A teaching notebook that draws one person's brain six ways: surface map, hard parcellation, soft parcellation (DiFuMo), network heatmap, gradients, and individual network map (PFM). For each one it explains the question it answers, the file types you can use, how to read it, and how it can mislead. It starts from public fMRIPrep output and shows every cleaning step. Template matching and Infomap are taught as two separate methods. All brain data comes from the Midnight Scan Club.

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
| `code/brain_map.py`, `soft_map.py`, `heatmap.py`, `pfm_map.py` | One script per figure type; options are listed at the top of each |
| `code/brainviz.py`, `prepare.py`, `lab.py` | Code they share |
| `code/clean.py` | fMRIPrep output to cleaned, smoothed signal (cortex) |
| `code/template_matching.py` | Template matching after Hermosillo et al. 2024 and ReproTM, in blocks so it fits in ordinary memory |
| `data/MSC01_template_matching_10_sessions.npy` | Our template matching result for all ten sessions, made ahead of time |

## Data

Midnight Scan Club ([ds000224](https://openneuro.org/datasets/ds000224), [Gordon et al. 2017](https://doi.org/10.1016/j.neuron.2017.07.011)), CC0 on OpenNeuro. The scans come from its fMRIPrep derivatives (`s3://openneuro-derivatives/fmriprep/ds000224-fmriprep`), and the thickness and Infomap maps from the MSC team's own files. Please cite it if you use this.

The network templates are downloaded at run time from [ReproTM](https://github.com/KateJGodfrey/ReproTM), which has no license file, so they are not copied here. Atlases to cite are listed at the end of the notebook.
