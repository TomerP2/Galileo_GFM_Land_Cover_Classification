# QGIS layer definitions

Save drag-and-drop `.qlr` files directly in this folder for both vector and raster
outputs, including their symbology. Keep datasets under `data/` and use relative
references from each `.qlr`, such as `../data/processed/elevation.tif` or
`../data/processed/boundaries.gpkg`. Use matching dataset stems; add a grouped
definition when several layers form a useful view.

Drag a `.qlr` into QGIS to load its styled layers. It references rather than embeds
the data, so share both folders together and preserve their layout. Reload the
definition to pick up later styling changes. Verify loading and styling in a fresh
QGIS project; report any visual review still pending.

Keep optional inspection projects (.qgz/.qgs) in `projects/`; their relative data
paths start at `../../data/`. Create `styles/` only if separate reusable `.qml`
styles or `.xml` symbol/ramp libraries are useful.

Version definitions and meaningful projects; omit caches and editor backups. Put
the layer inventory, definition paths, CRS, units, layer/band names, and retrieval
instructions in the main README or notebook as appropriate.
Read [geospatial guidance](../guides/geospatial.md).
PyQGIS remains optional; these folders do not require QGIS for ordinary analysis.

## Layer inventory

| `.qlr` | Data (relative to the `.qlr`) | Layers | CRS | Styling |
| --- | --- | --- | --- | --- |
| `geowiki_africa_first100.qlr` (notebook 0.07) | `../data/processed/gee/geowiki_africa_first100/qgis/` | `sites.gpkg`: `windows` (24 x 24 px download footprints with availability and ERA5/TerraClimate/VIIRS/LandScan values as attributes), `label_cells` (Geo-Wiki `class_id`/`class_name` per 10 m cell), `site_centres`; VRTs per UTM zone of `labels` (merged class 1–7, 0 = NoData), `s2_aggregate` (median of all 24 steps)/`s2_monthly` (uint16 DN, bands `S2_<step start>_<band>`), `s1_aggregate`/`s1_monthly` (dB), `srtm` (m, degrees) | vectors EPSG:4326; rasters per-site UTM (326xx/327xx) | labels and label cells by merged class (7 colours); S2 RGB B4/B3/B2 0–3000 DN (monthly shows the first step); S1 VV grey −25–0 dB; elevation Viridis 0–2500 m; windows red outline |
| `geowiki_africa_dev_subset.qlr` (notebook 0.10) | `../data/processed/geowiki/14871660/geowiki_africa_dev_subset.gpkg` | `dev_subset` (10,000 sites: merged class pixel counts, `unlabelled`, `dominant_class`, `inclusion_prob`), `validation` (20% validation split, same columns without `inclusion_prob`; off by default) | EPSG:4326 site-centre points | categorised by `dominant_class` (7 merged-class colours); dev subset circles, validation triangles |

The data are produced by running notebook 0.07 (first row, section 6) and 0.10 (second row, section 10a); each `.qlr` is written with QGIS's
own Python (`QGIS_PYTHON`). Visual review in QGIS is pending until the notebook has been run.
