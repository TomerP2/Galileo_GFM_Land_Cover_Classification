# A Solid Foundation? Geospatial Foundation Models for Land Cover Mapping in Africa

MGI master thesis, Tomer Peled, Wageningen University & Research (GRS).
Supervisors: Dainius Masiliunas, Nandika Tsendbazar.
Full proposal: [thesis-proposal.pdf](reports/proposal/LateX/thesis-proposal.pdf).

## The project
This thesis fine-tunes the GFM [Galileo](https://github.com/nasaharvest/galileo) for land cover classification in Africa and asks:

1. How does Galileo's accuracy in Africa compare to existing land cover maps?
2. How much do (a) extra input modalities and (b) monthly instead of yearly Sentinel-1/2 composites improve that accuracy?

**Data.** Training labels come from the Geo-Wiki 2015 reference dataset
(Lesiv et al., 2025): 44,644 African sites of 100 × 100 m with every 10 × 10 m cell
labelled (bare, crops, herbaceous, shrubs, trees, built-up, water). Testing uses the
independent WorldCover validation set (3,599 African sites). Inputs mirror Galileo's
pretraining: Sentinel-1, Sentinel-2 + NDVI, SRTM DEM, ERA5, TerraClimate, VIIRS,
LandScan and coordinates, downloaded from Google Earth Engine for 2015–2016.

**Method.**

```mermaid
flowchart LR
    GW["Target: Labeled 10x10m land cover dataset"] --> TRN
    GEE["Input: Sentinel-1, Sentinel-2, DEM,<br/> Climate, Night Lights, Population"] --> TRN
    TRN["Training Galileo for LCC"]
    TRN --> RQ1["RQ1: all modalities,<br/>monthly composites"]
    TRN --> RQ2a["RQ2a: add modalities<br/>one by one from S2 baseline"]
    TRN --> RQ2b["RQ2b: monthly vs yearly<br/>S1 / S2"]
```

## Project structure

```text
data/            raw/ & external/ (unchanged sources), interim/, processed/  — not in Git
notebooks/       numbered notebooks (see notebooks/README.md)
  downloading_preprocessing_target/  0.10 section 1: Geo-Wiki 2015 download, Africa, reclassification,
                                     train/val split + 10,000-site dev subset → HDF5 site file
  downloading_preprocessing_input/   0.04–0.06 Sentinel-1, Sentinel-2, SRTM for a test site;
                                     0.07 all modalities for 100 sites (HDF5 + QGIS; superseded by 0.11)
                                     0.08 S2 compositing: Galileo cloud score vs Cloud Score+
                                     0.11 section 2: walkthrough of inputs/ for 20 dev sites → HDF5 site file
  model_training/                    3.01 Galileo fine-tuning demo: loader, model (linear / UPerNet / U-Net head;
                                     frozen / LoRA / full), train_model() with W&B, smoke runs, Optuna MOTPE
src/tomer_peled_mgi_thesis/          reusable code: config (paths, .env), run logging
  single_file_galileo.py             Galileo model, copied unchanged from the Galileo repository
  classes.py                         merged classes 1-7 and the Geo-Wiki remapping
  h5store.py                         HDF5 site files (sites/, labels/; inputs/ added later)
  targets/                           reference data: geowiki (download, summary, label rows),
                                     sampling (Africa, validation split, dev subset), grid (UTM window),
                                     build (whole section 1 → HDF5)
  inputs/                            Earth Engine inputs (notebook 0.07): galileo_ee (Galileo's GEE
                                     functions, marked verbatim/changed), stack (steps, bands, site image),
                                     download (computePixels, staging), preprocess (stacks → HDF5 arrays),
                                     build (whole section 2 → appended to the HDF5, resumable)
runs/            generated tables, figures, executed notebooks, logs  — not in Git
reports/         proposal LaTeX source, figures and bibliography
tests/           pytest tests
guides/          working rules for agents (see AGENTS.md)
```

## How to run

Install [Pixi](https://pixi.prefix.dev/), then from the project root:

```bash
pixi install --locked
```

```bash
pixi run --locked notebook
```

Training (3.01) logs to [Weights & Biases](https://wandb.ai): run `pixi run wandb login` once, or set
`WANDB_MODE=offline` in `.env` to keep runs local (see `.env.example`). The environment installs CUDA PyTorch
(needs an NVIDIA driver for CUDA 13).

Earth Engine notebooks (0.04–0.06) need a Cloud project id: copy `.env.example` to
`.env`, set `EE_PROJECT`, and run `pixi run earthengine authenticate` once.
Each notebook can also run headless; the executed copy goes to `runs/notebooks/`:

| Task | Notebook |
| --- | --- |
| `pixi run --locked check-target-data` | 0.10 — section 1: fetch Geo-Wiki 2015 (~2 GB) and Natural Earth, select Africa, merged classes, train/val split, 10,000-site dev subset (≥ 40,000 px per class), heterogeneity → CSV, GeoPackage, `.qlr`, HDF5 site file |
| `pixi run --locked check-test-site-sentinel1` | 0.04 — Sentinel-1 monthly composites, one site |
| `pixi run --locked check-test-site-sentinel2` | 0.05 — Sentinel-2 + NDVI monthly composites, one site |
| `pixi run --locked check-test-site-srtm` | 0.06 — SRTM elevation and slope, one site |
| `pixi run --locked check-gee-inputs` | 0.11 — section 2 step by step for 20 dev-subset sites: download, preprocessing per modality, one-site figure of all modalities, availability, written into the HDF5 site file (~0.8 EECU-hours first run, none on reruns) |
| `pixi run --locked check-gee-100-sites` | 0.07 (superseded by 0.11) — all Galileo inputs for the first 100 African sites → HDF5 + QGIS files/`.qlr` |
| `pixi run --locked check-s2-cloudscore` | 0.08 — S2 composites with Galileo's cloud score vs Cloud Score+ for 100 sites: EECU, clear share, value differences |
| `pixi run --locked check-galileo-training` | 3.01 — Galileo fine-tuning demo on the train-split sites that have inputs: loader, every head / fine-tuning / patch-size option, baseline run logged to W&B, checkpoint reload and prediction, 3-trial Optuna MOTPE study (needs the Galileo weights in `data/external/galileo/`, see its README, and a CUDA GPU) |
| `pixi run --locked test` | pytest suite |

### Reference site file (section 1)

`build_geowiki_site_file()` runs every step of notebook 0.10 (which walks through it step by step)
and writes `data/processed/geowiki/14871660/geowiki_africa_2015.h5`: every labelled African
site with `split` (train/val), `dev_subset`, its UTM grid and 24 × 24 label rasters
(`labels/class`, merged classes; `labels/geowiki_class_id`). Input modalities are added to the
same file later, first for the dev subset, then for the remaining sites; the WorldCover test
set gets its own file in the same layout. The file is not overwritten unless `overwrite=True`.

```bash
pixi run --locked python -c "from tomer_peled_mgi_thesis.targets.build import build_geowiki_site_file; build_geowiki_site_file()"
```

### Input modalities (section 2)

`add_inputs_to_site_file()` downloads every Galileo input (S2, S1, SRTM, ERA5, TerraClimate, VIIRS,
LandScan, coordinates) for the sites of that file and appends them as `inputs/` and `quality/`
datasets, with the same layout and preprocessing as notebook 0.07. Dev-subset sites go first.
Requests run in parallel (35 threads). Each downloaded site is staged in
`data/interim/gee/geowiki_africa_2015/npy/`, and every 200 sites are written to the HDF5 file and
flagged in `quality/inputs_done`. The call is resumable: run it again after an interruption, and
finished sites are skipped while staged ones are reused without a new request. Failed sites are
listed in `failures.csv` in the staging folder and retried on the next call. Earth Engine costs about
150 EECU-seconds per site, so test with `max_sites=3`. Don't open the HDF5 file elsewhere while it runs.

```bash
pixi run --locked python -c "from tomer_peled_mgi_thesis.inputs.build import add_inputs_to_site_file; add_inputs_to_site_file(max_sites=3)"
```
