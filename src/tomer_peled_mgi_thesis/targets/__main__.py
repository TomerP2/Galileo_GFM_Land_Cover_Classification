"""Command line for section 1: build the HDF5 site file of the labelled African Geo-Wiki sites.

Run through Pixi:

    pixi run --locked build-targets

Calls `build.build_geowiki_site_file` with its default settings (validation split, 10,000-site dev
subset; see notebook 0.10). An existing file is kept unless `--overwrite` is given. The log goes
to `runs/` and the console.
"""

import argparse
from datetime import datetime, timezone

from tomer_peled_mgi_thesis.config import RUNS_DIR
from tomer_peled_mgi_thesis.run_logging import log_run
from tomer_peled_mgi_thesis.targets.build import GEOWIKI_H5, build_geowiki_site_file


def main(argv: list[str] | None = None) -> None:
    """Parse the command line and build the Geo-Wiki site file.

    Side effects: network access on the first run (~2 GB Geo-Wiki CSV, Natural Earth), cached
    files in `data/`, the HDF5 site file and a log file in `runs/` (see `build.build_geowiki_site_file`).

    Args:
        argv: Command-line arguments (None = `sys.argv`).

    Returns:
        None

    If the site file exists and `--overwrite` is not given, exit with a message (status 0) and change nothing.

    Examples:
        >>> main([])  # doctest: +SKIP
    """
    parser = argparse.ArgumentParser(
        prog="build-targets", description="Download Geo-Wiki 2015, select the labelled African sites, split off "
        f"the validation set, draw the dev subset and write the HDF5 site file ({GEOWIKI_H5.name}).")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace an existing site file, including any inputs already downloaded into it")
    args = parser.parse_args(argv)

    # The build checks this only when writing, after the full pipeline; stop before doing that work.
    if GEOWIKI_H5.exists() and not args.overwrite:
        parser.exit(message=f"{GEOWIKI_H5} already exists; nothing to do (use --overwrite to rebuild it).\n")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with log_run(RUNS_DIR / f"{stamp}-build-targets.log") as logger:
        path = build_geowiki_site_file(overwrite=args.overwrite)
        logger.info("Site file written: %s", path)


if __name__ == "__main__":
    main()
