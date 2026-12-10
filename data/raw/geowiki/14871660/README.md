# Geo-Wiki 2015 reference annotations

- Source: [Zenodo record 14871660, v1](https://zenodo.org/records/14871660), DOI `10.5281/zenodo.14871660`.
- License: CC BY 4.0. Credit Myroslava Lesiv and contributors; cite the record.
- Coverage: global, land-cover reference year 2015; nominal 10 m pixels grouped into 100-pixel sites.
- Original: `final_reference_data.csv`, 1,974,819,745 bytes; published MD5 `fa3c8699d479d30bdd15d7ee229da563`.
- Coordinates: `center_x` = longitude, `center_y` = latitude, WGS84 / EPSG:4326, degrees, as documented by Zenodo. Do not infer metre distances from these coordinates.
- IDs: `sampleid` identifies the site; `submission_item_id` identifies the annotation pixel; `validation_id` identifies a cluster annotation. The unlabeled export index is not a site ID.
- `reference_year` describes land cover; `timestamp` describes annotation time. Preserve the class names and IDs from the CSV.

Retrieve with `pixi run --locked check-target-data` from the project root.
The notebook caches original public record metadata as `zenodo_record.json`,
streams a full download, and verifies length and MD5 before accepting it.
Existing full originals are checked and never overwritten. No partial preview is
accepted for analysis. Verification time is printed in the executed notebook.

For initial verification in this thesis checkout, the unchanged complete CSV was
reused from the sibling `urban_data_exploration` project on 2026-10-14.
Its original acquisition time is unknown here; reuse is not a new Zenodo download.
Public record metadata was retrieved on 2026-10-14. Keep the executed acquisition
notebook under `runs/notebooks/` as evidence of the actual checksum check.

Data and metadata JSON are ignored by Git; this README is versioned. Global
site summaries go to `data/interim/geowiki/14871660/`; African summary tables
and figures go to `runs/tables/geowiki/14871660/` and `runs/figures/geowiki/14871660/`.
