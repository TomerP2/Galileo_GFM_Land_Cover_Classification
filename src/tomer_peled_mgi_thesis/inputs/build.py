"""Section 2 pipeline: Earth Engine inputs for the sites of an HDF5 site file, appended to that file.

`add_inputs_to_site_file` is the entry point for the main script. Each step is a function in
`download`, `preprocess` or `h5store`, so a notebook can also run them one by one.

Batching and resuming:
- One thread pool (`max_workers` parallel `computePixels` requests, below the 40-request quota)
  works through all pending sites. A slow site only holds up its own thread.
- Each downloaded site is staged as `{site_id}.npy` (atomic write), so nothing Earth Engine has
  computed is lost if the run stops.
- Every `write_every` staged sites, the main thread preprocesses them, writes their rows into the
  HDF5 file, sets `quality/inputs_done` (after the data), and deletes their staged files.
- A new call skips sites marked done, reuses staged files without a request, and retries sites
  that failed. The order is the dev subset first, then the remaining sites, in file order.
"""

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import ee
import h5py
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from tomer_peled_mgi_thesis.config import INTERIM_DATA_DIR
from tomer_peled_mgi_thesis.h5store import git_state, read_sites, require_site_datasets, write_site_rows
from tomer_peled_mgi_thesis.inputs import galileo_ee as g
from tomer_peled_mgi_thesis.inputs.download import initialise_ee, prepare_staging_dir, stage_site, staged_path
from tomer_peled_mgi_thesis.inputs.preprocess import CS_CLEAR_THRESH, load_staged, preprocess_stacks
from tomer_peled_mgi_thesis.inputs.stack import NODATA, PAD_DAYS, StackSpec
from tomer_peled_mgi_thesis.targets.build import GEOWIKI_H5

logger = logging.getLogger(__name__)

STAGING_DIR = INTERIM_DATA_DIR / "gee" / "geowiki_africa_2015" / "npy"
DONE = "quality/inputs_done"


def input_datasets(spec: StackSpec) -> dict[str, tuple[tuple[int, ...], np.dtype]]:
    """Per-site shape and dtype of every input/quality dataset, taken from `preprocess_stacks` itself.

    Args:
        spec: Stack specification.

    Returns:
        Dataset path -> (per-site shape, dtype), including `quality/inputs_done` (bool) last.

    Examples:
        >>> input_datasets(StackSpec())["inputs/s2"]
        ((24, 24, 24, 10), dtype('uint16'))
    """
    dummy = np.zeros((1, len(spec.band_names), spec.window_px, spec.window_px), np.float32)
    arrays = preprocess_stacks(dummy, np.zeros(1), np.zeros(1), spec)
    return {**{name: (a.shape[1:], a.dtype) for name, a in arrays.items()}, DONE: ((), np.dtype(bool))}


def landscan_images(spec: StackSpec) -> list[str]:
    """IDs of the LandScan images averaged for the padded study window (one `getInfo`).

    Args:
        spec: Stack specification.

    Returns:
        `system:index` of each image (expected: the 2016 and 2017 layers).

    Examples:
        >>> landscan_images(StackSpec())  # doctest: +SKIP
        ['2016', '2017']
    """
    pad = timedelta(days=PAD_DAYS)
    images = ee.ImageCollection(g.LANDSCAN_COLLECTION).filterDate(str(spec.start_date - pad), str(spec.end_date + pad))
    return images.aggregate_array("system:index").getInfo()


def input_attrs(spec: StackSpec, landscan_ids: list[str], cs_clear_thresh: float = CS_CLEAR_THRESH) -> tuple[dict, dict]:
    """Attributes of the `inputs` group and of each dataset (units, bands, NoData, sources, provenance).

    Args:
        spec: Stack specification.
        landscan_ids: From `landscan_images`.
        cs_clear_thresh: Clear-pixel threshold of `quality/s2_clear_frac`.

    Returns:
        `(group_attrs, dataset_attrs)` for `h5store.require_site_datasets`.

    Examples:
        >>> groups, datasets = input_attrs(StackSpec(), ["2016", "2017"])
        >>> datasets["inputs/s1"]["units"]
        'dB'
    """
    steps = [d.isoformat() for d in spec.step_starts]
    commit, dirty = git_state()
    group = dict(
        description="Galileo input modalities from Google Earth Engine, physical units; pixel arrays are "
                    "(site, y, x, [step,] band), coarse modalities are site means (site, [step,] band)",
        created_utc=datetime.now(timezone.utc).isoformat(), git_commit=commit, git_uncommitted_changes=dirty,
        code="tomer_peled_mgi_thesis.inputs (notebook 0.07)", galileo_commit=g.GALILEO_COMMIT,
        start_date=spec.start_date.isoformat(), end_date=spec.end_date.isoformat(), step_starts=steps,
        days_per_step=spec.days_per_step, galileo_months=spec.galileo_months, window_px=spec.window_px,
        pixel_m=spec.pixel_m, download_nodata=NODATA,
        note="physical values; Galileo gap filling, NDVI and normalisation belong in the loader; "
             "rows are valid only where quality/inputs_done is True",
    )
    step = dict(step_starts=steps)
    n = spec.n_steps
    datasets = {
        "inputs/s2": dict(bands=g.S2_BANDS, units="TOA reflectance x 10000 (DN)", nodata=0, source=g.S2_COLLECTION,
                          pixel_choice=g.CSP_COLLECTION, dims="site,y,x,step,band", **step),
        "inputs/s2_aggregate": dict(bands=g.S2_BANDS, units=f"DN, median of the {n} step composites", nodata=0,
                                    source=g.S2_COLLECTION, dims="site,y,x,1,band"),
        "inputs/s1": dict(bands=g.S1_BANDS, units="dB", nodata="NaN", source=g.S1_COLLECTION, dims="site,y,x,step,band", **step),
        "inputs/s1_aggregate": dict(bands=g.S1_BANDS, units=f"dB, median of the {n} step composites", nodata="NaN",
                                    source=g.S1_COLLECTION, dims="site,y,x,1,band"),
        "inputs/srtm": dict(bands=g.SRTM_BANDS, units="m, degrees", nodata="NaN", source=g.SRTM_COLLECTION, dims="site,y,x,band"),
        "inputs/era5": dict(bands=g.ERA5_BANDS, units="K, m", nodata="NaN", source=g.ERA5_COLLECTION, dims="site,step,band",
                            note="site mean of valid 10 m pixels; month = calendar month of the step start (Galileo)", **step),
        "inputs/terraclimate": dict(bands=g.TC_BANDS, units="raw GEE units (scale 0.1 mm)", nodata="NaN",
                                    source=g.TC_COLLECTION, dims="site,step,band",
                                    note="site mean of valid pixels; Galileo's unmask(0) = value * terraclimate_valid_frac", **step),
        "inputs/viirs": dict(bands=g.VIIRS_BANDS, units="nW/cm2/sr", nodata="NaN", source=g.VIIRS_COLLECTION,
                             dims="site,step,band", note="site mean of valid pixels; Galileo's unmask(0) = value * viirs_valid_frac", **step),
        "inputs/landscan": dict(bands=g.LANDSCAN_BANDS, units="people per cell", nodata="NaN", source=g.LANDSCAN_COLLECTION,
                                images=landscan_ids, dims="site,band", note="Galileo's unmask(0) = value * landscan_valid_frac"),
        "inputs/location": dict(bands=["x", "y", "z"], units="unit sphere", source="Galileo to_cartesian(sites/lat, sites/lon)",
                                dims="site,band"),
        "quality/s2_clear_frac": dict(note=f"share of window pixels with Cloud Score+ {g.CSP_SCORE_BAND} >= {cs_clear_thresh}", **step),
        **{f"quality/{s}_{f}": dict(note=note, **step) for s in ("s2", "s1") for f, note in (
            ("nstep", "images inside the step (S2: granules)"),
            ("nused", "real images the composite was made from (closest-date rule)"),
            ("days", "days from step midpoint to the closest used image; NaN = no image at all"))},
        DONE: dict(note="True once a site's inputs and quality arrays are written"),
    }
    datasets.update({f"quality/{m}_valid_frac": dict(note="share of valid window pixels", **({} if m in ("srtm", "landscan") else step))
                     for m in ("era5", "terraclimate", "viirs", "landscan", "srtm")})
    quality = dict(description="per-site data quality of the inputs (image availability, valid and clear "
                               "pixel shares); rows are valid only where quality/inputs_done is True")
    return {"inputs": group, "quality": quality}, datasets


def prepare_site_file(h5_path: Path, spec: StackSpec, landscan_ids: list[str]) -> None:
    """Create the empty input datasets in the site file (first call) or check them (later calls).

    Args:
        h5_path: HDF5 site file from section 1.
        spec: Stack specification.
        landscan_ids: From `landscan_images`.

    Returns:
        None.

    Raises:
        ValueError: If the file's inputs were started with different time steps.
        TypeError: If a dataset exists with another shape or dtype.

    Examples:
        >>> prepare_site_file(GEOWIKI_H5, StackSpec(), ["2016", "2017"])  # doctest: +SKIP
    """
    with h5py.File(h5_path, "r") as h5:
        stored = list(h5["inputs"].attrs["step_starts"]) if "inputs" in h5 else None
    if stored is not None and stored != [d.isoformat() for d in spec.step_starts]:
        raise ValueError(f"{h5_path} holds inputs for other time steps ({stored[0]}, ...); use another file")
    group_attrs, dataset_attrs = input_attrs(spec, landscan_ids)
    require_site_datasets(h5_path, input_datasets(spec), dataset_attrs, group_attrs)


def pending_sites(h5_path: Path, site_ids=None, dev_first: bool = True, max_sites: int | None = None) -> pd.DataFrame:
    """Sites whose inputs are not yet written, in download order.

    Args:
        h5_path: HDF5 site file.
        site_ids: Only these sites (None = all).
        dev_first: Dev-subset sites first (then file order).
        max_sites: Keep only the first n pending sites (for tests and partial runs).

    Returns:
        `sites/` rows plus `row` (position in the file).

    Examples:
        >>> pending_sites(GEOWIKI_H5, max_sites=3).site_id.tolist()  # doctest: +SKIP
    """
    sites = read_sites(h5_path).rename_axis("row").reset_index()
    with h5py.File(h5_path, "r") as h5:
        done = h5[DONE][()] if DONE in h5 else np.zeros(len(sites), bool)
    sites = sites[~done]
    if site_ids is not None:
        sites = sites[sites.site_id.isin(site_ids)]
    if dev_first and "dev_subset" in sites:
        sites = sites.sort_values("dev_subset", ascending=False, kind="stable")
    return sites.head(max_sites).reset_index(drop=True) if max_sites is not None else sites.reset_index(drop=True)


def write_staged_sites(h5_path: Path, sites: pd.DataFrame, staging_dir: Path, spec: StackSpec,
                       keep_staged: bool = False, cs_clear_thresh: float = CS_CLEAR_THRESH) -> None:
    """Preprocess staged sites, write their rows to the HDF5 file, mark them done, delete their staged files.

    Args:
        h5_path: HDF5 site file with input datasets (`prepare_site_file`).
        sites: Rows of `pending_sites` whose stacks are staged.
        staging_dir: Directory with `{site_id}.npy`.
        spec: Stack specification.
        keep_staged: Keep the staged files (about 1.4 MB per site).
        cs_clear_thresh: See `preprocess.quality_arrays`.

    Returns:
        None.

    Examples:
        >>> write_staged_sites(GEOWIKI_H5, pending_sites(GEOWIKI_H5, max_sites=3), STAGING_DIR, StackSpec())  # doctest: +SKIP
    """
    paths = [staged_path(staging_dir, s) for s in sites.site_id]
    arrays = preprocess_stacks(load_staged(paths), sites.lat.to_numpy(), sites.lon.to_numpy(), spec, cs_clear_thresh)
    arrays[DONE] = np.ones(len(sites), bool)  # last: set only after the data
    write_site_rows(h5_path, sites.row.to_numpy(), arrays)
    if not keep_staged:
        for path in paths:
            path.unlink()


def add_inputs_to_site_file(
    h5_path: Path = GEOWIKI_H5, staging_dir: Path = STAGING_DIR, spec: StackSpec = StackSpec(),
    site_ids=None, dev_first: bool = True, max_sites: int | None = None, max_workers: int = 35,
    write_every: int = 200, split_requests: bool = False, max_retries: int = 6, keep_staged: bool = False,
    max_consecutive_failures: int = 25, workload_tag: str | None = None,
) -> pd.DataFrame:
    """Download, preprocess and append the Earth Engine inputs of all pending sites to the HDF5 site file.

    Resumable: call it again after an interruption or failures (see the module docstring). Do not
    open the HDF5 file in another process while this runs. Side effects: Earth Engine requests
    (EECU), staged files in `staging_dir` (deleted once written unless `keep_staged`), the HDF5 file,
    and `staging_dir/failures.csv` (overwritten each call).

    Args:
        h5_path: HDF5 site file from section 1 (`targets.build.build_geowiki_site_file`).
        staging_dir: Directory for staged `.npy` stacks.
        spec: Stack specification (study window, steps, window).
        site_ids: Only these sites (None = all).
        dev_first: Dev-subset sites first.
        max_sites: At most this many pending sites in this call (use a few for tests: ~150 EECU-s per site).
        max_workers: Parallel requests (Earth Engine allows 40 concurrent on the high-volume endpoint).
        write_every: Staged sites per HDF5 write (memory ~3 MB per site).
        split_requests: Always use the six-part split plan.
        max_retries: Attempts per request for transient errors.
        keep_staged: Keep staged files after writing.
        max_consecutive_failures: Stop the run after this many failed sites in a row (e.g. login or quota problems).
        workload_tag: Optional Earth Engine workload tag (EECU lookup in Cloud Monitoring).

    Returns:
        One row per attempted site: `site_id`, `status` (`downloaded`, `staged` or `failed`),
        `n_requests`, `seconds`, `error`.

    Raises:
        RuntimeError: After `max_consecutive_failures` failures in a row (written sites are kept).

    Examples:
        >>> log = add_inputs_to_site_file(max_sites=3)  # doctest: +SKIP
        >>> log.status.value_counts().to_dict()  # doctest: +SKIP
        {'downloaded': 3}
    """
    initialise_ee(workload_tag)
    prepare_staging_dir(staging_dir, spec)
    prepare_site_file(h5_path, spec, landscan_images(spec))
    sites = pending_sites(h5_path, site_ids, dev_first, max_sites)
    logger.info("%d pending sites in %s; staging in %s", len(sites), h5_path, staging_dir)

    log, ready, consecutive_failures = [], [], 0
    pool = ThreadPoolExecutor(max_workers=max_workers)
    try:
        futures = {pool.submit(stage_site, s.site_id, s.epsg, s.x_min, s.y_max, spec, staging_dir,
                               split_requests, max_retries): i for i, s in enumerate(sites.itertuples())}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Sites"):
            i = futures[future]
            try:
                log.append(future.result())
                ready.append(i)
                consecutive_failures = 0
            except Exception as err:  # recorded and retried on the next call
                log.append({"site_id": sites.site_id[i], "status": "failed", "error": str(err)[:1000]})
                consecutive_failures += 1
                if consecutive_failures >= max_consecutive_failures:
                    raise RuntimeError(f"{consecutive_failures} sites failed in a row; last error: {err}") from err
            if len(ready) >= write_every:
                write_staged_sites(h5_path, sites.iloc[ready], staging_dir, spec, keep_staged)
                ready = []
        if ready:
            write_staged_sites(h5_path, sites.iloc[ready], staging_dir, spec, keep_staged)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)  # on Ctrl-C: drop queued requests; staged files stay

    log = pd.DataFrame(log, columns=["site_id", "status", "n_requests", "seconds", "error"])
    failures = log[log.status == "failed"]
    failures.to_csv(staging_dir / "failures.csv", index=False)
    logger.info("Written: %d sites (%d downloaded, %d from staged files); failed: %d",
                (log.status != "failed").sum(), (log.status == "downloaded").sum(), (log.status == "staged").sum(), len(failures))
    if len(failures):
        logger.warning("%d sites failed (%s); call again to retry them", len(failures), staging_dir / "failures.csv")
    return log
