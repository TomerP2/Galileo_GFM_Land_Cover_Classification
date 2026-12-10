# `geowiki_africa_2015.h5` — training/validation site file

One HDF5 file holding, for every labelled African Geo-Wiki 2015 site, its labels and (once
downloaded) all Galileo input modalities. It is the training and validation data of the thesis;
the WorldCover test set will get its own file with the same layout.

| | |
| --- | --- |
| Sites | 44,242 (35,393 `train`, 8,849 `val`); 10,000 train sites flagged `dev_subset` |
| Window | 24 × 24 px of 10 m in the site's own UTM zone: the 10 × 10 labelled Geo-Wiki cells plus 7 unlabelled context px on each side |
| Time | 24 steps of 30 days, 2015-07-01 to 2017-05-21 (step starts in the `step_starts` attribute) |
| Labels source | Geo-Wiki 2015 reference data, Zenodo record 14871660 (Lesiv et al., 2025) |
| Inputs source | Google Earth Engine, using Galileo's export code (commit in `inputs` attrs) |

**Every array has the site as its first axis**, so row *i* of any dataset belongs to row *i*
of `sites/`. Input rows are only valid where `quality/inputs_done` is True; unwritten rows
read as NaN (floats) or 0.

## Layout

### `sites/` — one 1-D array per site attribute

| Dataset | Content |
| --- | --- |
| `site_id` | Geo-Wiki `sampleid` |
| `split` | `train` or `val` (site-level, stratified by dominant class, 20 % val) |
| `dev_subset` | True for the 10,000-site development subset (drawn from `train`) |
| `inclusion_prob` | Dev-subset inclusion probability (NaN for `val`) |
| `dominant_class` | Most frequent merged class of the site |
| `label_source` | `geowiki2015` |
| `lat`, `lon` | Site centre, WGS84 degrees |
| `epsg`, `x_min`, `y_max` | UTM CRS and top-left window corner (m) |
| `grid_residual_m` | RMS offset of Geo-Wiki cell centres from the 10 m grid |
| `n_labelled`, `n_outside` | Cells inside / outside the window |

Read with `h5store.read_sites(path)` (decodes the byte strings).

### `labels/` — `(site, y, x)` rasters

| Dataset | dtype | Content |
| --- | --- | --- |
| `class` | uint8 | Merged classes 1–7: Bare, Crops, Herbaceous, Shrubs, Trees, Built-up, Water. 0 = context margin or Geo-Wiki "Not sure" |
| `geowiki_class_id` | uint16 | Original Geo-Wiki class IDs (0 = none) |

### `inputs/` — Galileo input modalities (physical values)

| Dataset | Shape per site | dtype | Bands, units | NoData |
| --- | --- | --- | --- | --- |
| `s2` | (24, 24, 24, 10) y, x, step, band | uint16 | B2–B8A, B11, B12; TOA reflectance × 10,000 | 0 |
| `s2_aggregate` | (24, 24, 1, 10) | uint16 | per-pixel median of the 24 steps | 0 |
| `s1` | (24, 24, 24, 2) | float16 | VV, VH; dB | NaN |
| `s1_aggregate` | (24, 24, 1, 2) | float16 | per-pixel median of the 24 steps | NaN |
| `srtm` | (24, 24, 2) | float16 | elevation (m), slope (°) | NaN |
| `era5` | (24, 2) step, band | float32 | 2 m temperature (K), precipitation (m) | NaN |
| `terraclimate` | (24, 3) | float32 | def, soil, aet (raw GEE units) | NaN |
| `viirs` | (24, 1) | float32 | night lights avg_rad (nW/cm²/sr) | NaN |
| `landscan` | (1,) | float32 | population (people per cell), 2016–2017 mean | NaN |
| `location` | (3,) | float32 | site centre as x, y, z on the unit sphere | – |

S2/S1 are 30-day composites (S2 pixels chosen with Cloud Score+); the `_aggregate` versions are
the single-composite alternative for RQ2b. ERA5, TerraClimate, VIIRS and LandScan are site means
of the valid pixels. NDVI, Galileo's gap filling and normalisation are **not** applied here;
they belong in the data loader.

### `quality/` — per-site data quality

| Dataset | Shape per site | Content |
| --- | --- | --- |
| `inputs_done` | () | True once the site's inputs and quality arrays are written |
| `s2_clear_frac` | (24,) | Share of window pixels with Cloud Score+ ≥ 0.6, per step |
| `{s2,s1}_nstep` | (24,) | Images inside the step |
| `{s2,s1}_nused` | (24,) | Images the composite was made from |
| `{s2,s1}_days` | (24,) | Days from step midpoint to the closest used image (NaN = none) |
| `{era5,terraclimate,viirs}_valid_frac` | (24,) | Share of valid window pixels, per step |
| `{landscan,srtm}_valid_frac` | () | Share of valid window pixels |

## Metadata in the file

Most of the above is also stored as HDF5 attributes: provenance and split settings on the root
(`source`, `created_utc`, `git_commit`, `split_*`), the time steps and Galileo commit on
`inputs/`, and `bands`, `units`, `nodata`, `dims`, `source` and notes on each dataset. List them
with `h5py.File(path)["inputs/s2"].attrs`.

## How it is made

1. **Sites and labels** (notebook 0.10): `targets.build.build_geowiki_site_file()` writes
   `sites/` and `labels/`.
2. **Inputs** (notebook 0.11): `inputs.build.add_inputs_to_site_file()` appends `inputs/` and
   `quality/`, dev-subset sites first, resumably in batches of 200.

See the project [README](../../../../README.md) for the commands. Storage: one site per HDF5
chunk (lzf), so reading one site is cheap and unfilled sites take no space. Do not open the
file elsewhere while inputs are being written.
