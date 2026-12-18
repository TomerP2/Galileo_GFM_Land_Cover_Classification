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
  downloading_preprocessing_input/   0.08 S2 compositing: Galileo cloud score vs Cloud Score+
                                     0.11 section 2: walkthrough of inputs/ for 20 dev sites → HDF5 site file
                                     0.12 site file inventory: target data, download progress, images per site
                                     0.13 EECU usage: this month vs 1,000 EECU-h allowance, hourly last 7 days,
                                     EECU per downloaded site → EECU-h and months needed for all sites
                                     0.15 between-site variety of the inputs, per modality and majority class
                                     0.16 per-pixel inputs vs the target class (effect size, AUC, within-site);
                                     S1/S2 time-series metrics for Crops / Herbaceous / Shrubs
  model_training/                    3.01 first lightweight Galileo model (laptop; superseded by 3.03)
                                     3.02 training on one GPU of Anunna (WUR HPC): clone on Lustre, copy the site
                                     file, Slurm jobs (environment, training), monitor, cost
                                     3.03 walkthrough of training/ and one trained model (run on Anunna by 3.02):
                                     loader, encoder levels, decoders, fine-tuning modes, schedule, training,
                                     validation metrics, confusion matrix, prediction maps, tuning and RQ configs
                                     3.04 test tuning study on 2 Anunna GPUs (laptop): job folder with the local code,
                                     chain environment -> GPU smoke test -> 2 Optuna workers -> results; status, cost
                                     3.05 results of the test study (run on Anunna by 3.04): trials, learning curves,
                                     best trial scores, confusion matrix, prediction maps, time estimate of the full study
                                     3.06 the full tuning study (laptop): 2 chains of 3-day worker jobs for 14 days,
                                     48 h per trial; status, cost, logs and journal
                                     3.07 start design of the tuning study: 20 balanced first trials (pairs, decoders,
                                     fine-tuning, Latin hypercube learning rates), run order and schedule
hpc/             Slurm job scripts for Anunna: pixi-install (environment), pixi-task-gpu (a Pixi task on one GPU),
                 hpt-smoke.sh (GPU smoke test before a tuning study), hpt-status.sbatch (daily status mail of a study)
src/tomer_peled_mgi_thesis/          reusable code: config (paths, .env), run logging
  single_file_galileo.py             Galileo model, copied unchanged from the Galileo repository
  classes.py                         merged classes 1-7 and the Geo-Wiki remapping
  h5store.py                         HDF5 site files (sites/, labels/; inputs/ added later)
  targets/                           reference data: geowiki (download, summary, label rows),
                                     sampling (Africa, validation split, dev subset), grid (UTM window),
                                     build (whole section 1 → HDF5), __main__ (`build-targets` command)
  inputs/                            Earth Engine inputs (notebook 0.11): galileo_ee (Galileo's GEE
                                     functions, marked verbatim/changed), stack (steps, bands, site image),
                                     download (computePixels, staging), preprocess (stacks → HDF5 arrays),
                                     build (whole section 2 → appended to the HDF5, resumable),
                                     __main__ (`download-inputs` command: dev / train / val / all sites)
  training/                          Galileo training (notebook 3.03), laid out as Galileo's src/: config
                                     (TrainConfig), dataset (HDF5 -> Galileo inputs, marked verbatim/changed),
                                     encoder (levels), decoders (Galileo linear; MLP and random forest after
                                     Ball et al. 2026; U-Net and UPerNet after Escofet et al. 2025, from
                                     TerraTorch), model (fine-tuning modes, checkpoints), finetune (training
                                     loop, random forest fit, W&B, resuming), metrics,
                                     tuning (Optuna TPE, time limit), experiments (RQ1 / RQ2a / RQ2b configs),
                                     __main__ (`train-galileo`, `tune-galileo` commands)
runs/            generated tables, figures, logs  — not in Git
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

Training (3.03, `train-galileo`, `tune-galileo`) logs to [Weights & Biases](https://wandb.ai), team `tomer-a-peled`, project `Tomer Thesis`: run `pixi run wandb login` once, or set
`WANDB_MODE=offline` in `.env` to keep runs local (see `.env.example`). If W&B cannot be reached when a run starts, training retries
twice (after 1 and 2 minutes) and then logs that run offline instead of stopping; upload it later with
`pixi run wandb sync runs/wandb/offline-run-*`. The environment installs CUDA PyTorch
(needs an NVIDIA driver for CUDA 13). Training saves a checkpoint after every epoch in `runs/models/<run name>/`; rerunning
after an interruption resumes from the last finished epoch.

The test tuning study runs from [3.04](notebooks/model_training/3.04-tp-anunna-hpt-test.ipynb) on the laptop: it puts the
pushed commit plus the local changes into a job folder on Lustre (`hpt/<study>/`, inputs linked to the 3.02 clone) and
submits a chain of jobs (environment, a GPU smoke test `hpc/hpt-smoke.sh` with the opt-in test
`tests/integration/test_training_gpu.py`, two `tune-galileo` workers, and 3.05). Rerun it to see the status and, once
the study has ended, fetch the executed 3.05. The full study runs the same way from
[3.06](notebooks/model_training/3.06-tp-anunna-hpt-study.ipynb): 48 h per trial (so Galileo Base with patch 2 trains all
20 epochs), 14 days, each worker a chain of 3-day jobs (the GPU partition's limit) that each start no trial that could
outlast their own time limit (`--finish-within`). Its first 20 trials are a balanced start design from
[3.07](notebooks/model_training/3.07-tp-hpt-start-design.ipynb) (`src/tomer_peled_mgi_thesis/training/start_design.csv`),
which every worker job queues with `--design`; TPE chooses the rest. The study needs no watching: a trial whose worker
died is resumed from its last epoch by the next worker (a heartbeat per epoch, `tuning.recover_stale_trials`), Slurm
mails `ANUNNA_MAIL` (in `.env`) when a job fails, `hpc/hpt-status.sbatch` mails a status report every morning, and
3.06 checks the A100 nodes, maintenance reservations, the quota and mail before it submits.

Models are trained on Anunna (WUR HPC), not on the laptop: run [3.02](notebooks/model_training/3.02-tp-anunna-training-job.ipynb)
from the laptop: it clones the pushed commit into Lustre, copies the site file and Galileo weights, builds the
environment in a CPU job and runs 3.03 in a single-GPU job, then reports its use and cost. The same GPU job script runs
the training commands (`hpc/pixi-task-gpu.sbatch train-galileo ...` or `tune-galileo ...`, see below). It needs `ANUNNA_USER`,
`ANUNNA_PROJECT` and an ssh-agent in `.env` (see `.env.example` and the notebook's section 0). The lock includes
`linux-64` for this.

Earth Engine notebooks (0.08, 0.11, 0.13, 0.14) need a Cloud project id: copy `.env.example` to
`.env`, set `EE_PROJECT`, and run `pixi run earthengine authenticate` once.
Each notebook can also run headless; it is executed in place, so its outputs are saved in the notebook in `notebooks/` (and visible on GitHub):

| Task | Notebook |
| --- | --- |
| `pixi run --locked check-target-data` | 0.10 — section 1: fetch Geo-Wiki 2015 (~2 GB) and Natural Earth, select Africa, merged classes, train/val split, 10,000-site dev subset (≥ 40,000 px per class), heterogeneity → CSV, GeoPackage, `.qlr`, HDF5 site file |
| `pixi run --locked check-gee-inputs` | 0.11 — section 2 step by step for 20 dev-subset sites: download, preprocessing per modality, one-site figure of all modalities, availability, written into the HDF5 site file (~0.8 EECU-hours first run, none on reruns) |
| `pixi run --locked check-site-file-inventory` | 0.12 — status of the HDF5 site file: sites with target data, sites with inputs written (per split / dev subset, map), completeness per modality, S2/S1 images and steps with data per site, map of sites with / without S1; read-only, safe while `download-inputs` runs |
| `pixi run --locked check-gee-eecu-usage` | 0.13 — Earth Engine EECU-hours used this calendar month vs the 1,000-hour allowance, per hour over the last 7 days, and EECU per site downloaded into the HDF5 site file, extrapolated to all sites (EECU-hours and months of allowance still needed) (Cloud Monitoring); read-only |
| `pixi run --locked check-site-input-variety` | 0.15 — site means of every input for the completed sites: spread between sites vs over time, correlation between modalities, differences between majority classes (Kruskal-Wallis effect size, boxplots, class profiles); read-only |
| `pixi run --locked check-pixel-input-class` | 0.16 — per labelled pixel of the completed sites: which inputs differ between the pixel classes (Kruskal-Wallis effect size vs the majority-class one of 0.15, boxplots), which input tells which class apart (one-vs-rest AUC), and what the per-pixel inputs still separate within a site; for Crops / Herbaceous / Shrubs, phenology metrics from the S1 and S2 time series (timing relative to the rain peak, green-up and senescence rates, dry-season level, S1 seasonal change), pairwise AUC and a site-grouped gradient-boosting check (means vs + time series); read-only |
| `pixi run --locked check-s2-cloudscore` | 0.08 — S2 composites with Galileo's cloud score vs Cloud Score+ for 100 sites: EECU, clear share, value differences |
| `pixi run --locked check-galileo-training` | 3.03 — step-by-step walkthrough of the `training` package and one trained model (the 3.01 run: Tiny, LoRA, patch 4, U-Net head, class-balanced cross-entropy; ~25 min on an A100): trained on the train-split sites with inputs, evaluated on the validation-split sites with inputs against a majority-class baseline (per-class F1, confusion matrix, prediction maps), logged to W&B with a checkpoint in `runs/models/`; run on Anunna through 3.02 (needs the Galileo weights in `data/external/galileo/`, see its README, and a GPU) |
| `pixi run --locked train-galileo --name <run>` | one training run without the notebook (Slurm: `hpc/pixi-task-gpu.sbatch train-galileo ...`): `--set field=value` / `--config file.json` change the `TrainConfig`, `--train-sites dev|train`, `--max-train-sites`, `--stop-after`; resumes from `runs/models/<run>/last.pt` when rerun. `--help` lists the options |
| `pixi run --locked tune-galileo --study <name>` | one worker of an Optuna study (single-objective TPE after 20 start-up trials, random or a `--design` table: maximise validation macro F1 over model size, patch size, decoder (linear, MLP, U-Net, UperNet), fine-tuning and the two learning rates); `--max-train-hours 3` (required) is the time limit of each trial; jobs with the same `--study` share `runs/tuning/<name>.journal` and run trials in parallel; `--finish-by 2026-12-17T08:30` makes a worker start no trial that could end later, `--finish-within 71.5` the same counted in hours from the worker's start (for chained Slurm jobs); `--design src/tomer_peled_mgi_thesis/training/start_design.csv` queues the start design (3.07) once per study |
| `pixi run --locked check-hpt-test-results` | 3.05 — results of the test tuning study, executed on Anunna by the last job of 3.04: trials per worker, validation macro F1 per hyperparameter, learning curves and hours per epoch, best trial on all validation sites (scores vs majority class, per-class table, confusion matrix, prediction maps), time estimate of the full study |
| `pixi run --locked build-targets` | section 1 without the notebook: Geo-Wiki download, Africa, merged classes, train/val split, dev subset → HDF5 site file. Keeps an existing file; `--overwrite` replaces it, including downloaded inputs. See [Reference site file](#reference-site-file-section-1) |
| `pixi run --locked download-inputs --sites dev` | section 2 for a group of sites: `--sites dev` (10,000-site dev subset, default), `train` (all train-split sites, dev included), `val` (validation split) or `all`; add `--max-sites 3` to test (~150 EECU-s per site) and `--keep-staged` to keep every downloaded site as a backup (~1.4 MB per site). Resumable: rerun the same command after an interruption. See [Input modalities](#input-modalities-section-2) |
| `pixi run --locked test` | pytest suite |

### Reference site file (section 1)

`build_geowiki_site_file()` runs every step of notebook 0.10 (which walks through it step by step)
and writes `data/processed/geowiki/14871660/geowiki_africa_2015.h5`: every labelled African
site with `split` (train/val), `dev_subset`, its UTM grid and 24 × 24 label rasters
(`labels/class`, merged classes; `labels/geowiki_class_id`). Input modalities are added to the
same file later, first for the dev subset, then for the remaining sites; the WorldCover test
set gets its own file in the same layout. The file is not overwritten unless `overwrite=True`.

```bash
pixi run --locked build-targets
```

Or call the function directly (to change its settings):

```bash
pixi run --locked python -c "from tomer_peled_mgi_thesis.targets.build import build_geowiki_site_file; build_geowiki_site_file()"
```

### Input modalities (section 2)

`add_inputs_to_site_file()` downloads every Galileo input (S2, S1, SRTM, ERA5, TerraClimate, VIIRS,
LandScan, coordinates) for the sites of that file and appends them as `inputs/` and `quality/`
datasets, with the same layout and preprocessing as notebook 0.11. Dev-subset sites go first.
Requests run in parallel (35 threads). Each downloaded site is staged in
`data/interim/gee/geowiki_africa_2015/npy/`, and every 200 sites are written to the HDF5 file and
flagged in `quality/inputs_done`. The call is resumable: run it again after an interruption, and
finished sites are skipped while staged ones are reused without a new request. Failed sites are
listed in `failures.csv` in the staging folder and retried on the next call. Earth Engine costs about
150 EECU-seconds per site, so test with `max_sites=3`. Don't open the HDF5 file elsewhere while it runs.

To download one group of sites, use the `download-inputs` task (`--help` lists the options; the log
goes to `runs/`):

```bash
pixi run --locked download-inputs --sites dev --max-sites 3
pixi run --locked download-inputs --sites dev
pixi run --locked download-inputs --sites val
pixi run --locked download-inputs --sites train
```

Add `--keep-staged` to keep each site's staged `.npy` after it is written, as a backup of the
downloads (~1.4 MB per site: ~14 GB for the dev subset, ~60 GB for all sites). If the HDF5 file is
lost or corrupted, rebuild it with `pixi run --locked build-targets --overwrite` and rerun
`download-inputs`: staged sites are written from their files without new Earth Engine requests.

Or call the function directly:

```bash
pixi run --locked python -c "from tomer_peled_mgi_thesis.inputs.build import add_inputs_to_site_file; add_inputs_to_site_file(max_sites=3)"
```
