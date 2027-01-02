# Ways to visualize brain data: a lab demo

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ricardjocelyn/brain-visualization/blob/main/lab-demo/brain_figures_demo.ipynb)

A teaching notebook that draws one person's brain six ways: surface map, hard parcellation, soft parcellation (DiFuMo), network heatmap, gradients, and individual network map (PFM). For each one it explains the question it answers, what you need, how to read it, and how it can mislead. All brain data comes from the Midnight Scan Club.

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
| `data/pfm_templates.npz` | Network templates from nine Midnight Scan Club participants, made with `code/make_pfm_templates.py` |

## Data

Midnight Scan Club ([ds000224](https://openneuro.org/datasets/ds000224), [Gordon et al. 2017](https://doi.org/10.1016/j.neuron.2017.07.011)), CC0 on OpenNeuro. Please cite it if you use this. Atlases to cite are listed at the end of the notebook.
