"""HDF5 site files: one file per reference dataset, one row per site in every per-site array.

Layout (notebook 0.07; section 1 writes `sites/` and `labels/`, section 2 adds the rest):

    sites/    one 1-D array per site attribute (site_id, split, dev_subset, epsg, x_min, ...)
    labels/   class (N, H, W) uint8 merged classes | <source>_class_id (N, H, W) source IDs
    inputs/   per-modality input arrays (section 2)
    quality/  per-site data-quality arrays (section 2)

Arrays with more than one dimension are stored one site per chunk with lzf compression, so
a loader reads one site per access and unfilled sites take no space.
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
        dataset_attrs: Dataset path (e.g. `"labels/class"`) -> attributes.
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
