# Earth Engine inputs: first 100 African Geo-Wiki 2015 sites

Created by [notebook 0.07](../../../../notebooks/downloading_preprocessing_input/0.07-tp-gee-100-sites-download-preprocess.ipynb)
(`pixi run --locked check-gee-100-sites`). Acquisition date: the UTC stamp of the run log in `runs/`.

- Sites: the first 100 African sites (in order of first appearance) of Geo-Wiki 2015,
  Zenodo record 14871660 (see `../../geowiki/14871660/README.md`); Africa per notebook 0.10.
- `npy/{sampleid}.npy`: one float32 array `(bands, 24, 24)` per site, as returned by
  `ee.data.computePixels` (NoData = -9999). Band order is in `band_names.json`.
- Grid: each site's own UTM zone (EPSG 326xx/327xx), 10 m pixels, 24 x 24 px window with the
  10 x 10 labelled cells on pixels 7..16. Window origins are in the HDF5 file (`sites/x_min`, `sites/y_max`).
- Time: 24 thirty-day steps from 2015-07-01 to 2017-06-20 (Galileo `DAYS_PER_TIMESTEP`).
- Processing follows Galileo (github.com/nasaharvest/galileo, MIT, commit `0f0b5b9`); deviations are listed in the notebook.

| Bands | Earth Engine asset | Licence / terms |
| --- | --- | --- |
| `S2_{step}_{B2..B12}` | `COPERNICUS/S2_HARMONIZED` | Copernicus Sentinel data terms |
| `S2_{step}_cs` (Cloud Score+ of the chosen pixel; also picks the pixel) | `GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED` | Google, CC BY 4.0 |
| `S1_{step}_{VV,VH}` (dB) | `COPERNICUS/S1_GRD` | Copernicus Sentinel data terms |
| `SRTM_elevation`, `SRTM_slope` | `USGS/SRTMGL1_003` | NASA/USGS, public domain |
| `ERA5_{step}_{temperature_2m,total_precipitation_sum}` | `ECMWF/ERA5_LAND/MONTHLY_AGGR` | Copernicus C3S licence |
| `TC_{step}_{def,soil,aet}` (raw, scale 0.1 mm) | `IDAHO_EPSCOR/TERRACLIMATE` | CC0 |
| `VIIRS_{step}_avg_rad` | `NOAA/VIIRS/DNB/MONTHLY_V1/VCMCFG` | Earth Observation Group, Payne Institute; cite Elvidge et al. |
| `LS_b1` | `projects/sat-io/open-datasets/ORNL/LANDSCAN_GLOBAL` | LandScan Global, ORNL, CC BY 4.0 |
| `AVAIL_{S2,S1}_{step}_{nstep,nused,days}` | derived (image counts) | - |

Re-running the notebook skips sites whose `.npy` exists; delete a file to download it again.
Data files are ignored by Git; this README is versioned.
