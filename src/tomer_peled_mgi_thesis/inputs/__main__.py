"""Command line for section 2: download the Earth Engine inputs of a group of sites.

Run through Pixi (extra arguments are passed on):

    pixi run --locked download-inputs --sites dev --max-sites 3
    pixi run --locked download-inputs --sites train
    pixi run --locked download-inputs --sites val
    pixi run --locked download-inputs --sites all

Calls `build.add_inputs_to_site_file` for the chosen sites, so a run is resumable: run the
same command again after an interruption or failures. The log goes to `runs/` and the console.

`--keep-staged` keeps every site's staged stack as a backup of the downloads: if the HDF5 file is
lost or corrupted, rebuild it (`build-targets --overwrite`) and rerun this command; staged sites
are written from their files without new Earth Engine requests.
"""

import argparse
from datetime import datetime, timezone

import pandas as pd

from tomer_peled_mgi_thesis.config import RUNS_DIR
from tomer_peled_mgi_thesis.h5store import read_sites
from tomer_peled_mgi_thesis.inputs.build import add_inputs_to_site_file
from tomer_peled_mgi_thesis.run_logging import log_run
from tomer_peled_mgi_thesis.targets.build import GEOWIKI_H5

SITE_GROUPS = ("dev", "train", "val", "all")


def select_site_ids(sites: pd.DataFrame, group: str) -> pd.Series:
    """Site IDs of one group of an HDF5 site file.

    Groups: `dev` (the development subset, all in the train split), `train` (every train-split
    site, dev subset included), `val` (the validation split) and `all` (every site in the file).

    Args:
        sites: `sites/` table of the site file (`h5store.read_sites`), with `site_id`, `split`
            ("train" or "val") and `dev_subset` (bool) columns.
        group: One of `SITE_GROUPS`.

    Returns:
        The selected `site_id` values, in file order.

    Raises:
        ValueError: Unknown group.

    Examples:
        >>> sites = pd.DataFrame({"site_id": [1, 2, 3], "split": ["train", "train", "val"],
        ...                       "dev_subset": [True, False, False]})
        >>> select_site_ids(sites, "dev").tolist(), select_site_ids(sites, "train").tolist()
        ([1], [1, 2])
    """
    masks = {"dev": sites.dev_subset.astype(bool), "train": sites.split == "train",
             "val": sites.split == "val", "all": pd.Series(True, index=sites.index)}
    if group not in masks:
        raise ValueError(f"Unknown site group {group!r}; choose from {SITE_GROUPS}")
    return sites.site_id[masks[group]]


def main(argv: list[str] | None = None) -> None:
    """Parse the command line and add the inputs of the chosen sites to the Geo-Wiki site file.

    Side effects: Earth Engine requests (~150 EECU-s per site), staged files, the HDF5 site
    file and a log file in `runs/` (see `build.add_inputs_to_site_file`).

    Args:
        argv: Command-line arguments (None = `sys.argv`).

    Returns:
        None

    Examples:
        >>> main(["--sites", "dev", "--max-sites", "3"])  # doctest: +SKIP
    """
    parser = argparse.ArgumentParser(
        prog="download-inputs", description="Download and preprocess the Earth Engine inputs of a group of "
        "Geo-Wiki sites into the HDF5 site file. Resumable: finished sites are skipped.")
    parser.add_argument("--sites", choices=SITE_GROUPS, default="dev",
                        help="dev: 10,000-site dev subset; train: all train-split sites (dev included); "
                             "val: validation split; all: every site (default: dev)")
    parser.add_argument("--max-sites", type=int, default=None,
                        help="at most this many pending sites in this run (test with 3)")
    parser.add_argument("--workers", type=int, default=35, help="parallel Earth Engine requests (max 40)")
    parser.add_argument("--keep-staged", action="store_true",
                        help="keep each site's staged .npy after it is written (~1.4 MB per site), as a backup: "
                             "if the HDF5 file is lost, rebuild it and rerun without new Earth Engine requests")
    args = parser.parse_args(argv)

    site_ids = select_site_ids(read_sites(GEOWIKI_H5), args.sites)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with log_run(RUNS_DIR / f"{stamp}-download-inputs-{args.sites}.log") as logger:
        logger.info("Site group %s: %d sites in %s", args.sites, len(site_ids), GEOWIKI_H5)
        add_inputs_to_site_file(site_ids=site_ids, max_sites=args.max_sites, max_workers=args.workers,
                                keep_staged=args.keep_staged, workload_tag=f"download-inputs-{args.sites}")


if __name__ == "__main__":
    main()
