"""Download one site's input stack with `ee.data.computePixels` and stage it as `.npy` (notebook 0.07, 2a and 2f).

One request per site on the high-volume endpoint returns the whole stack as a NumPy array. Staged
files are written atomically and skipped if they exist, so nothing Earth Engine has computed (and
billed) is lost when a run is interrupted. Running many sites in parallel is `inputs.build`'s job.
"""

import io
import json
import logging
import random
import time
from pathlib import Path

import ee
import numpy as np
import requests
from googleapiclient.errors import HttpError
from numpy.lib.recfunctions import structured_to_unstructured

from tomer_peled_mgi_thesis import config
from tomer_peled_mgi_thesis.inputs.stack import StackSpec, bands_for, build_site_image, site_region, site_request_grid, split_plan

logger = logging.getLogger(__name__)

HIGH_VOLUME_URL = "https://earthengine-highvolume.googleapis.com"
# Transient errors: rate/concurrency limits (40 concurrent requests per project, 100 requests/s), the per-user
# concurrent-aggregation limit (the availability bands use size()/aggregate_min), server errors and timeouts.
RETRYABLE = ("429", "Too Many Requests", "Too many concurrent aggregations", "500", "502", "503", "504",
             "deadline", "Deadline", "timed out", "Timeout", "Computation timed out", "Connection", "quota")


def initialise_ee(workload_tag: str | None = None) -> None:  # Galileo: eo.get_ee_credentials / EarthEngineExporter.__init__ (changed)
    """Log in to Earth Engine on the high-volume endpoint.

    Uses a service account if `EE_SERVICE_ACCOUNT_KEY_FILE` is set, otherwise the saved user login;
    a missing or stale user login opens a one-time browser login. Changed from Galileo: credentials
    and project come from the project config (`.env`) instead of GCP_SA_KEY / a hard-coded project.
    Side effects: global Earth Engine state; one tiny request to fail early on a bad login.

    Args:
        workload_tag: Optional Earth Engine workload tag for every following request, so this run's
            EECU can be looked up in Cloud Monitoring.

    Returns:
        None.

    Examples:
        >>> initialise_ee("tp-inputs-dev")  # doctest: +SKIP
    """
    credentials = "persistent"
    if config.EE_SERVICE_ACCOUNT_KEY_FILE:
        credentials = ee.ServiceAccountCredentials(config.EE_SERVICE_ACCOUNT_EMAIL, config.EE_SERVICE_ACCOUNT_KEY_FILE)

    def init() -> None:
        ee.Initialize(credentials=credentials, project=config.EE_PROJECT, opt_url=HIGH_VOLUME_URL)  # Galileo url mode
        ee.Number(1).getInfo()  # fail here, not inside the download threads

    try:
        init()
    except (ee.EEException, HttpError):  # a stale token surfaces as a 401 HttpError
        if credentials != "persistent":
            raise
        ee.Authenticate(force=True)
        init()
    if workload_tag:
        ee.data.setDefaultWorkloadTag(workload_tag)


def compute_pixels_with_retry(request: dict, max_retries: int = 6) -> np.ndarray:
    """Call `ee.data.computePixels` (raw `NPY` format); retry transient errors with exponential backoff.

    Raw `.npy` bytes are used instead of `NUMPY_NDARRAY`, because the client's own `np.load` rejects
    the ~15 kB header of ~600 named bands.

    Args:
        request: computePixels request with `fileFormat="NPY"`.
        max_retries: Attempts in total for rate limits, timeouts and server errors.

    Returns:
        The structured array (one field per band).

    Raises:
        ee.EEException, HttpError, requests.RequestException: Non-transient errors, or after the last attempt.

    Examples:
        >>> compute_pixels_with_retry({"expression": image, "fileFormat": "NPY", "grid": grid})  # doctest: +SKIP
    """
    for attempt in range(max_retries):
        try:
            return np.load(io.BytesIO(ee.data.computePixels(request)), max_header_size=1_000_000)
        except (ee.EEException, HttpError, requests.exceptions.RequestException) as err:
            if attempt == max_retries - 1 or not any(s in str(err) for s in RETRYABLE):
                raise
            time.sleep(min(64, 2 ** attempt) + random.random())


def fetch(image: ee.Image, grid: dict, bands: list[str], max_retries: int = 6) -> np.ndarray:
    """Request `bands` of `image` on `grid` as `(H, W, C)` float32, in the order of `bands`.

    Examples:
        >>> fetch(image, grid, ["SRTM_elevation"]).shape  # doctest: +SKIP
        (24, 24, 1)
    """
    arr = compute_pixels_with_retry({"expression": image, "fileFormat": "NPY", "bandIds": bands, "grid": grid},
                                    max_retries)
    return structured_to_unstructured(arr[bands]).astype(np.float32)


def fetch_site(epsg: int, x_min: float, y_max: float, spec: StackSpec,
               split_requests: bool = False, max_retries: int = 6) -> tuple[np.ndarray, int]:
    """Download the full stack of one site: one request, or the six-part split plan on a memory-limit error.

    Asking the full image for fewer bands does not avoid the memory limit (it concerns the whole image
    description); smaller images built per part do.

    Args:
        epsg, x_min, y_max: Site grid (`sites/epsg`, `sites/x_min`, `sites/y_max`).
        spec: Stack specification.
        split_requests: Always use the split plan.
        max_retries: See `compute_pixels_with_retry`.

    Returns:
        `(stack, n_requests)`: stack `(H, W, len(spec.band_names))` float32, masked pixels = `NODATA`.

    Examples:
        >>> stack, n = fetch_site(32733, 712_275.0, 9_100_075.0, StackSpec())  # doctest: +SKIP
    """
    region, grid = site_region(epsg, x_min, y_max, spec), site_request_grid(epsg, x_min, y_max, spec)
    if not split_requests:
        try:
            return fetch(build_site_image(region, spec), grid, spec.band_names, max_retries), 1
        except (ee.EEException, HttpError) as err:
            if "memory limit" not in str(err):
                raise
            logger.info("Memory limit at EPSG:%s (%.0f, %.0f); using the split plan", epsg, x_min, y_max)

    plan = split_plan(spec)
    out = np.full((spec.window_px, spec.window_px, len(spec.band_names)), np.nan, np.float32)
    for keys, steps in plan:
        names = [b for bands in bands_for(spec, keys, steps).values() for b in bands]
        out[..., [spec.band_index[b] for b in names]] = fetch(build_site_image(region, spec, keys, steps), grid, names, max_retries)
    assert not np.isnan(out).any(), "split plan left bands unfilled"  # NODATA, not NaN, marks masked pixels
    return out, len(plan)


def staged_path(staging_dir: Path, site_id: int) -> Path:
    """Path of a site's staged stack.

    Examples:
        >>> staged_path(Path("npy"), 1151194).name
        '1151194.npy'
    """
    return staging_dir / f"{site_id}.npy"


def stage_site(site_id: int, epsg: int, x_min: float, y_max: float, spec: StackSpec, staging_dir: Path,
               split_requests: bool = False, max_retries: int = 6) -> dict:
    """Download one site's stack to `staging_dir/{site_id}.npy` unless that file exists.

    The array is saved as `(bands, H, W)` float32 under a temporary name and then renamed, so an
    interrupted write never leaves a truncated file that later runs would accept. Thread-safe for
    different sites.

    Args:
        site_id: Site ID (file name).
        epsg, x_min, y_max: Site grid.
        spec: Stack specification.
        staging_dir: Existing staging directory.
        split_requests, max_retries: See `fetch_site`.

    Returns:
        `{"site_id", "status", "n_requests", "seconds"}`; status is `staged` (already there) or `downloaded`.

    Examples:
        >>> stage_site(1151194, 32733, 712_275.0, 9_100_075.0, StackSpec(), Path("npy"))  # doctest: +SKIP
    """
    path = staged_path(staging_dir, site_id)
    if path.exists():
        return {"site_id": site_id, "status": "staged", "n_requests": 0, "seconds": 0.0}
    t0 = time.perf_counter()
    stack, n_requests = fetch_site(epsg, x_min, y_max, spec, split_requests, max_retries)
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, np.moveaxis(stack, -1, 0))
    tmp.replace(path)
    return {"site_id": site_id, "status": "downloaded", "n_requests": n_requests, "seconds": time.perf_counter() - t0}


def prepare_staging_dir(staging_dir: Path, spec: StackSpec) -> Path:
    """Create the staging directory and record its band layout in `band_names.json`.

    Staged files from an older band layout would be skipped by the download and then split wrongly,
    so a mismatch stops the run.

    Args:
        staging_dir: Directory for `{site_id}.npy` files.
        spec: Stack specification.

    Returns:
        `staging_dir`.

    Raises:
        RuntimeError: If staged files exist with a different band layout.

    Examples:
        >>> import tempfile
        >>> prepare_staging_dir(Path(tempfile.mkdtemp()), StackSpec()).exists()
        True
    """
    staging_dir.mkdir(parents=True, exist_ok=True)
    names_path = staging_dir / "band_names.json"
    if (names_path.exists() and json.loads(names_path.read_text()) != spec.band_names
            and any(staging_dir.glob("*.npy"))):
        raise RuntimeError(f"{staging_dir} holds stacks with a different band layout; move or delete them first")
    names_path.write_text(json.dumps(spec.band_names, indent=0))
    return staging_dir
