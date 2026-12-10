"""HDF5 site files: one file per reference dataset, one row per site in every per-site array.

Layout (notebook 0.07; section 1 writes `sites/` and `labels/`, section 2 adds the rest):

    sites/    one 1-D array per site attribute (site_id, split, dev_subset, epsg, x_min, ...)
    labels/   class (N, H, W) uint8 merged classes | <source>_class_id (N, H, W) source IDs
    inputs/   per-modality input arrays (section 2, `inputs.build`)
    quality/  per-site data-quality arrays and `inputs_done` (section 2)

Per-site arrays of at least `PER_SITE_CHUNK_MIN` values are stored one site per chunk with lzf
compression, so a loader reads one site per access and unfilled sites take no space. Smaller
per-site arrays use automatic chunks. Section 2 creates its datasets empty for all sites
(`require_site_datasets`) and fills them in batches (`write_site_rows`).
"""

import subprocess
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from tomer_peled_mgi_thesis.config import PROJECT_ROOT


def git_state() -> tuple[str, bool]:
    """Return this repository's HEAD commit and whether there are uncommitted changes.

    The commit alone does not capture uncommitted source, hence the flag.

    Returns:
        `(commit, dirty)`; commit is "" if Git is unavailable.

    Examples:
        >>> commit, dirty = git_state()  # doctest: +SKIP
    """
    run = lambda *args: subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True).stdout.strip()
    return run("rev-parse", "HEAD"), bool(run("status", "--porcelain"))


def _to_h5(values: np.ndarray) -> np.ndarray:
    """Convert object/str arrays to fixed-length bytes, which h5py stores natively."""
    return values.astype("S") if values.dtype.kind in "OU" else values


def create_site_file(
    path: Path, sites: pd.DataFrame, labels: dict[str, np.ndarray],
    attrs: dict | None = None, dataset_attrs: dict[str, dict] | None = None, overwrite: bool = False,
) -> Path:
    """Create an HDF5 site file with the `sites/` and `labels/` groups.

    Side effects: creates the parent directory and writes `path`. Root attributes always
    include `created_utc`, `git_commit` and `git_uncommitted_changes`.

    Args:
        path: Output file.
        sites: One row per site; every column becomes `sites/<column>`. String columns are
            stored as fixed-length bytes (decode with `read_sites`).
        labels: Name -> array with first dimension `len(sites)`; stored as `labels/<name>`.
        attrs: Extra root attributes (provenance, grid and split settings).
        dataset_attrs: Dataset or group path (e.g. `"labels/class"`, `"sites"`) -> attributes.
        overwrite: Replace an existing file. False by default, because a filled file also
            holds the downloaded inputs.

    Returns:
        `path`.

    Raises:
        FileExistsError: If `path` exists and `overwrite` is False.

    Examples:
        >>> import tempfile
        >>> out = Path(tempfile.mkdtemp()) / "sites.h5"
        >>> sites = pd.DataFrame({"site_id": [1, 2], "split": ["train", "val"]})
        >>> _ = create_site_file(out, sites, {"class": np.zeros((2, 24, 24), np.uint8)})
        >>> read_sites(out).split.tolist()
        ['train', 'val']
    """
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass overwrite=True to replace it (and any downloaded inputs)")
    path.parent.mkdir(parents=True, exist_ok=True)
    commit, dirty = git_state()
    with h5py.File(path, "w") as h5:
        h5.attrs.update({"created_utc": datetime.now(timezone.utc).isoformat(), "git_commit": commit,
                         "git_uncommitted_changes": dirty, **(attrs or {})})
        site_group = h5.create_group("sites", track_order=True)  # keep column order for read_sites
        for column in sites:
            site_group.create_dataset(column, data=_to_h5(sites[column].to_numpy()))
        label_group = h5.create_group("labels", track_order=True)
        for name, array in labels.items():
            label_group.create_dataset(name, data=array, chunks=(1, *array.shape[1:]), compression="lzf")
        for key, values in (dataset_attrs or {}).items():
            h5[key].attrs.update(values)
    return path


def read_sites(path: Path) -> pd.DataFrame:
    """Read the `sites/` group of an HDF5 site file into a frame (byte strings decoded).

    Args:
        path: HDF5 site file.

    Returns:
        One row per site (file order), one column per `sites/` dataset.

    Examples:
        >>> read_sites(H5_PATH).columns.tolist()[:2]  # doctest: +SKIP
        ['site_id', 'split']
    """
    with h5py.File(path, "r") as h5:
        columns = {name: h5["sites"][name][()] for name in h5["sites"]}
    frame = pd.DataFrame(columns)
    for name in frame:
        if frame[name].dtype == object:
            frame[name] = frame[name].str.decode("utf-8")
    return frame


PER_SITE_CHUNK_MIN = 256  # values per site from which a dataset is chunked one site per chunk


def require_site_datasets(
    path: Path, datasets: dict[str, tuple[tuple[int, ...], np.dtype]],
    dataset_attrs: dict[str, dict] | None = None, group_attrs: dict[str, dict] | None = None,
) -> None:
    """Create empty per-site datasets in an existing site file, or check that they already match.

    Each dataset gets shape `(N, *per_site_shape)` with N = number of sites in `sites/site_id`.
    Unwritten values read as the fill value: NaN for floats, 0 (False) otherwise. Attributes are only
    written when a dataset or group is created. Side effect: modifies `path`.

    Args:
        path: HDF5 site file (from `create_site_file`).
        datasets: Dataset path -> (per-site shape, dtype).
        dataset_attrs: Dataset path -> attributes.
        group_attrs: Group name -> attributes.

    Returns:
        None.

    Raises:
        TypeError: If a dataset exists with another shape or dtype (h5py `require_dataset`).

    Examples:
        >>> import tempfile
        >>> out = Path(tempfile.mkdtemp()) / "sites.h5"
        >>> _ = create_site_file(out, pd.DataFrame({"site_id": [1, 2]}), {})
        >>> require_site_datasets(out, {"inputs/srtm": ((24, 24, 2), np.dtype("float16"))})
        >>> with h5py.File(out) as h5:
        ...     h5["inputs/srtm"].shape, bool(np.isnan(h5["inputs/srtm"][1]).all())
        ((2, 24, 24, 2), True)
    """
    with h5py.File(path, "r+") as h5:
        n_sites = len(h5["sites/site_id"])
        for name, attrs in (group_attrs or {}).items():
            if name not in h5:
                h5.create_group(name, track_order=True).attrs.update(attrs)
        for name, (shape, dtype) in datasets.items():
            exists = name in h5
            per_site = int(np.prod(shape)) >= PER_SITE_CHUNK_MIN
            ds = h5.require_dataset(
                name, shape=(n_sites, *shape), dtype=dtype, exact=True, compression="lzf",
                chunks=(1, *shape) if per_site else True,
                fillvalue=np.nan if np.dtype(dtype).kind == "f" else 0)
            if not exists:
                ds.attrs.update((dataset_attrs or {}).get(name, {}))


def write_site_rows(path: Path, rows: np.ndarray, arrays: dict[str, np.ndarray]) -> None:
    """Write per-site arrays into existing datasets at the given site rows.

    Arrays are written in dict order, so a completion flag placed last is only set after the data.
    The file is closed (flushed) on return. Side effect: modifies `path`.

    Args:
        path: HDF5 site file.
        rows: Site row numbers (positions in `sites/`), unique, any order.
        arrays: Dataset path -> array whose first dimension matches `rows`.

    Returns:
        None.

    Examples:
        >>> import tempfile
        >>> out = Path(tempfile.mkdtemp()) / "sites.h5"
        >>> _ = create_site_file(out, pd.DataFrame({"site_id": [1, 2, 3]}), {})
        >>> require_site_datasets(out, {"inputs/landscan": ((1,), np.dtype("float32"))})
        >>> write_site_rows(out, np.array([2, 0]), {"inputs/landscan": np.array([[30.0], [10.0]], np.float32)})
        >>> with h5py.File(out) as h5:
        ...     h5["inputs/landscan"][:, 0].tolist()
        [10.0, nan, 30.0]
    """
    order = np.argsort(rows)  # h5py writes need increasing indices
    with h5py.File(path, "r+") as h5:
        for name, values in arrays.items():
            h5[name][rows[order]] = values[order]
