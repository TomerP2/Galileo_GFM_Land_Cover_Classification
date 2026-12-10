"""Section 1 pipeline: Geo-Wiki 2015 download -> African sites -> split/subset -> HDF5 site file.

Each step is a function in `geowiki`, `sampling`, `grid`, `classes` or `h5store`, so notebooks
can run them one by one. `write_geowiki_site_file` writes the HDF5 from a finished split table
(notebook 0.10); `build_geowiki_site_file` runs every step for the main script.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from tomer_peled_mgi_thesis.classes import GEOWIKI_TO_MERGED, MERGED_CLASSES, class_lookup, merge_class_counts, reclassify
from tomer_peled_mgi_thesis.config import PROCESSED_DATA_DIR
from tomer_peled_mgi_thesis.h5store import create_site_file
from tomer_peled_mgi_thesis.targets import geowiki
from tomer_peled_mgi_thesis.targets.grid import CONTEXT_PX, PIXEL_M, WINDOW_PX, site_grids
from tomer_peled_mgi_thesis.targets.sampling import select_africa, split_and_subsample

logger = logging.getLogger(__name__)

GEOWIKI_H5 = PROCESSED_DATA_DIR / "geowiki" / str(geowiki.RECORD_ID) / "geowiki_africa_2015.h5"
SPLIT_NAMES = {"train_pool": "train", "validation": "val"}

# Site-file layout, shared by the Geo-Wiki file and the WorldCover test file (`h5store`); bump on changes.
SITE_FILE_LAYOUT_VERSION = 1
SITE_FILE_README = (
    "Every dataset has the site as its first axis: row i belongs to row i of sites/. "
    "sites/: one 1-D array per site attribute. labels/: (site, y, x) label rasters. "
    "inputs/: Galileo input modalities in physical units. quality/: per-site data quality; "
    "inputs/ and quality/ rows are valid only where quality/inputs_done is True. "
    "Bands, units, NoData and dims are in each dataset's attributes."
)


def build_geowiki_site_file(
    h5_path: Path = GEOWIKI_H5, validation_fraction: float = 0.2, n_dev_sites: int = 10_000,
    min_pixels: int = 40_000, calibration_margin: float = 1.03, seed: int = 42, max_draws: int = 50,
    lat_band_deg: float = 1.0, window_px: int = WINDOW_PX, context_px: int = CONTEXT_PX,
    pixel_m: float = PIXEL_M, overwrite: bool = False,
) -> Path:
    """Build the HDF5 site file of all labelled African Geo-Wiki 2015 sites.

    Downloads (or verifies) the Geo-Wiki CSV and Natural Earth boundaries, selects African
    sites, remaps to the merged classes, splits off the validation set and draws the
    development subset (notebook 0.10), then writes the file with `write_geowiki_site_file`.
    All labelled sites are stored; the `dev_subset` flag marks the subset, so inputs can be
    downloaded for the subset first and for the remaining sites later without rebuilding.

    Side effects: network access on the first run, the cached site summary in
    `data/interim/geowiki/14871660/`, and the HDF5 file.

    Args:
        h5_path: Output HDF5 file.
        validation_fraction: Share of sites in the validation split.
        n_dev_sites: Development subset size (sites).
        min_pixels: Minimum labelled pixels per class in the subset.
        calibration_margin: See `sampling.inclusion_probabilities`.
        seed: Seed of the split and the first subset draw.
        max_draws: See `sampling.draw_sites`.
        lat_band_deg: See `sampling.draw_sites`.
        window_px: Label/input window edge (pixels).
        context_px: Unlabelled context pixels on each side of the site.
        pixel_m: Pixel size (metres).
        overwrite: Replace an existing file (and any inputs already stored in it).

    Returns:
        `h5_path`.

    Raises:
        FileExistsError: If `h5_path` exists and `overwrite` is False.

    Examples:
        >>> path = build_geowiki_site_file()  # doctest: +SKIP
        >>> read_sites(path).dev_subset.sum()  # doctest: +SKIP
        10000
    """
    csv_path = geowiki.download_geowiki()
    boundary_path = geowiki.download_natural_earth()

    # Site summary -> African sites -> merged class counts -> split and dev subset.
    summary, class_labels = geowiki.load_site_summary(csv_path)
    africa = summary[select_africa(summary, boundary_path)].reset_index(drop=True)
    merged = merge_class_counts(africa, class_labels)
    split_settings = dict(validation_fraction=validation_fraction, n_dev_sites=n_dev_sites, min_pixels=min_pixels,
                          calibration_margin=calibration_margin, seed=seed, lat_band_deg=lat_band_deg)
    table = split_and_subsample(merged, validation_fraction, n_dev_sites, min_pixels,
                                calibration_margin, seed, max_draws, lat_band_deg)
    logger.info("%d African sites; %d labelled; %d in the dev subset",
                len(merged), (table.split != "excluded").sum(), table.dev_subset.sum())

    return write_geowiki_site_file(table, class_labels, h5_path, csv_path, split_settings,
                                   window_px, context_px, pixel_m, overwrite)


def write_geowiki_site_file(
    split_table: pd.DataFrame, class_labels: pd.DataFrame, h5_path: Path = GEOWIKI_H5,
    csv_path: Path = geowiki.GEOWIKI_CSV, split_settings: dict | None = None,
    window_px: int = WINDOW_PX, context_px: int = CONTEXT_PX, pixel_m: float = PIXEL_M, overwrite: bool = False,
) -> Path:
    """Rasterise the labels of the split sites and write the HDF5 site file.

    Sites with split `excluded` (no labelled cell) are left out. The cell labels are read from
    the CSV (latest annotation per cell), placed on each site's UTM window (`grid.site_grids`)
    and remapped to the merged classes. Side effects: reads the 2 GB CSV once (about a minute)
    and writes `h5_path`.

    Args:
        split_table: Output of `sampling.split_and_subsample` / `sampling.assign_splits`.
        class_labels: Geo-Wiki classes (`class_id`, `class_name`).
        h5_path: Output HDF5 file.
        csv_path: The Geo-Wiki CSV.
        split_settings: Split/subset parameters, stored as root attributes (provenance).
        window_px: Window edge (pixels).
        context_px: Unlabelled context pixels on each side of the site.
        pixel_m: Pixel size (metres).
        overwrite: Replace an existing file (and any inputs already stored in it).

    Returns:
        `h5_path`.

    Raises:
        FileExistsError: If `h5_path` exists and `overwrite` is False.

    Examples:
        >>> write_geowiki_site_file(split_table, class_labels, split_settings={"seed": 42})  # doctest: +SKIP
    """
    table = split_table[split_table.split != "excluded"].reset_index(drop=True)

    # Cell labels -> per-site UTM grid and label rasters.
    rows = geowiki.read_label_rows(table.sampleid, csv_path)
    grids, source_ids = site_grids(rows, table.sampleid.to_numpy(), window_px, context_px, pixel_m)
    merged_labels = reclassify(source_ids, class_lookup(class_labels))

    sites = grids.rename(columns={"sampleid": "site_id"}).assign(
        split=table.split.map(SPLIT_NAMES), dev_subset=table.dev_subset,
        inclusion_prob=table.inclusion_prob, dominant_class=table.dominant_class, label_source="geowiki2015",
    ).astype({"epsg": np.int32, "grid_residual_m": np.float32, "n_labelled": np.int16, "n_outside": np.int16})
    sites = sites[["site_id", "split", "dev_subset", "inclusion_prob", "dominant_class", "label_source",
                   "lat", "lon", "epsg", "x_min", "y_max", "grid_residual_m", "n_labelled", "n_outside"]]

    source = f"Geo-Wiki 2015 reference data, Zenodo {geowiki.RECORD_ID} ({geowiki.FILE_NAME})"
    attrs = dict(
        description="Labelled African Geo-Wiki 2015 sites (train/val) for fine-tuning Galileo for land cover "
                    "classification: site table, label rasters and, once added, Galileo input modalities",
        layout_version=SITE_FILE_LAYOUT_VERSION, readme=SITE_FILE_README,
        source=source, window_px=window_px, context_px=context_px, pixel_m=pixel_m,
        crs_note="each site in its own UTM CRS (sites/epsg); x_min, y_max = window top-left corner",
        africa_rule="mean cell centre covered by Natural Earth 1:110m CONTINENT == Africa",
        split_note="site-level validation split stratified by dominant class; dev subset drawn from the "
                   "training pool by calibrated systematic PPS sampling (Zhu et al. 2016 minimum per class)",
        **{f"split_{key}": value for key, value in (split_settings or {}).items()},
    )
    dataset_attrs = {
        "sites": dict(description="one 1-D array per site attribute, one row per site"),
        "labels": dict(description=f"(site, y, x) label rasters on the {window_px} x {window_px} px window; "
                                   f"the labelled cells are the centre, {context_px} px of unlabelled context on each side"),
        "sites/site_id": dict(note="Geo-Wiki sampleid"),
        "sites/dev_subset": dict(note="True for the development subset (drawn from the training pool)"),
        "sites/dominant_class": dict(note="most frequent merged class of the site"),
        "sites/lat": dict(units="degrees (EPSG:4326)", note="site centre = mean of the labelled cell centres"),
        "sites/lon": dict(units="degrees (EPSG:4326)", note="site centre = mean of the labelled cell centres"),
        "sites/epsg": dict(note="UTM EPSG code of the site's window"),
        "sites/x_min": dict(units="m (sites/epsg)", note="window top-left corner, easting"),
        "sites/y_max": dict(units="m (sites/epsg)", note="window top-left corner, northing"),
        "sites/grid_residual_m": dict(units="m", note=f"RMS offset of the cell centres from the {pixel_m:g} m pixel centres"),
        "sites/n_labelled": dict(note="labelled cells inside the window"),
        "sites/n_outside": dict(note="labelled cells that fell outside the window"),
        "labels/class": dict(units="merged class number", nodata=0, class_numbers=list(MERGED_CLASSES),
                             class_names=list(MERGED_CLASSES.values()), dims="site,y,x",
                             geowiki_to_class=[f"{n} -> {GEOWIKI_TO_MERGED[n]}" for n in class_labels.class_name],
                             note="0 = unlabelled margin or Geo-Wiki 'Not sure'"),
        "labels/geowiki_class_id": dict(units="Geo-Wiki class_id", nodata=0, source=source,
                                        class_ids=class_labels.class_id.tolist(),
                                        class_names=class_labels.class_name.tolist(), dims="site,y,x"),
        "sites/inclusion_prob": dict(note="dev-subset inclusion probability; NaN for validation sites"),
        "sites/split": dict(note="train = training pool, val = validation"),
    }
    return create_site_file(h5_path, sites, {"class": merged_labels, "geowiki_class_id": source_ids},
                            attrs, dataset_attrs, overwrite)


