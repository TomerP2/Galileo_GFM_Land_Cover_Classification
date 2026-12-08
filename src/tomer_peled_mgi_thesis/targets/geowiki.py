"""Geo-Wiki 2015 reference data (Lesiv et al., 2025; Zenodo 14871660, CC BY 4.0).

Acquisition of the pinned CSV release and the Natural Earth country boundaries, a per-site
summary of the ~2 GB CSV, and the label rows of selected sites. The CSV holds one row per
labelled 10 m cell; `sampleid` identifies the 100 x 100 m site and `center_x`/`center_y`
are WGS84 longitude/latitude of the cell centre. The reference year is 2015.
"""

import hashlib
import json
import logging
from pathlib import Path

import pandas as pd
import requests

from tomer_peled_mgi_thesis.config import EXTERNAL_DATA_DIR, INTERIM_DATA_DIR, RAW_DATA_DIR

logger = logging.getLogger(__name__)

RECORD_ID = 14871660
FILE_NAME = "final_reference_data.csv"
EXPECTED_MD5 = "fa3c8699d479d30bdd15d7ee229da563"
BOUNDARY_URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_admin_0_countries.geojson"
BOUNDARY_SHA256 = "6866c877d39cba9c357620878839b336d569f8c662d3cfab4cb1dbe2d39c977f"

GEOWIKI_DIR = RAW_DATA_DIR / "geowiki" / str(RECORD_ID)
GEOWIKI_CSV = GEOWIKI_DIR / FILE_NAME
SUMMARY_DIR = INTERIM_DATA_DIR / "geowiki" / str(RECORD_ID)
BOUNDARY_PATH = EXTERNAL_DATA_DIR / "natural_earth" / "countries.geojson"


def download_geowiki(target_dir: Path = GEOWIKI_DIR) -> Path:
    """Download the pinned Geo-Wiki 2015 CSV, or verify an existing copy.

    Side effects: creates `target_dir`, caches the Zenodo record as `zenodo_record.json`
    and streams the CSV to a `.part` file that is renamed only after its size and MD5 match
    the release. An existing CSV is never overwritten. Needs internet only for the first run.

    Args:
        target_dir: Directory for the CSV and the cached record metadata.

    Returns:
        Path of the verified CSV.

    Raises:
        ValueError: If the record, file size or MD5 differs from the pinned release.

    Examples:
        >>> csv_path = download_geowiki()  # doctest: +SKIP
        >>> csv_path.name  # doctest: +SKIP
        'final_reference_data.csv'
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    csv_path = target_dir / FILE_NAME
    metadata_path = target_dir / "zenodo_record.json"

    # Pinned record metadata (cached, so later runs verify offline).
    if metadata_path.exists():
        record = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    else:
        response = requests.get(f"https://zenodo.org/api/records/{RECORD_ID}", timeout=(30, 120))
        response.raise_for_status()
        record = response.json()
        metadata_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    file_info = next(item for item in record["files"] if item["key"] == FILE_NAME)
    if file_info["checksum"] != f"md5:{EXPECTED_MD5}":
        raise ValueError("Zenodo metadata differs from the pinned CSV release")

    # Download to a .part file; publish it only after verification.
    downloaded = not csv_path.exists()
    candidate = csv_path.with_suffix(".csv.part") if downloaded else csv_path
    if downloaded:
        logger.info("Downloading %s (%d bytes)", FILE_NAME, file_info["size"])
        with requests.get(file_info["links"]["self"], stream=True, timeout=(30, 180)) as response:
            response.raise_for_status()
            with candidate.open("wb") as handle:
                for block in response.iter_content(chunk_size=1024 * 1024):
                    handle.write(block)

    if candidate.stat().st_size != file_info["size"]:
        raise ValueError("CSV length differs from the published file; do not use this input")
    with candidate.open("rb") as handle:
        if hashlib.file_digest(handle, "md5").hexdigest() != EXPECTED_MD5:
            raise ValueError("CSV checksum differs from the published file; original was not overwritten")
    if downloaded:
        candidate.rename(csv_path)
    return csv_path


def download_natural_earth(target_path: Path = BOUNDARY_PATH) -> Path:
    """Download the Natural Earth 1:110m countries GeoJSON, or verify an existing copy.

    The SHA256 pins the exact file content even though the upstream URL follows a branch.
    Side effects: creates the parent directory and writes the file if it does not exist.

    Args:
        target_path: Where to store the unchanged GeoJSON.

    Returns:
        Path of the verified GeoJSON.

    Raises:
        ValueError: If the content differs from the pinned SHA256.

    Examples:
        >>> download_natural_earth().name  # doctest: +SKIP
        'countries.geojson'
    """
    downloaded = not target_path.exists()
    if downloaded:
        response = requests.get(BOUNDARY_URL, timeout=(30, 120))
        response.raise_for_status()
        content = response.content
    else:
        content = target_path.read_bytes()
    if hashlib.sha256(content).hexdigest() != BOUNDARY_SHA256:
        raise ValueError("Natural Earth boundary changed; review the source before changing its pinned checksum")
    if downloaded:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_bytes(content)
    return target_path


def summarize_sites(csv_path: Path = GEOWIKI_CSV, chunk_rows: int = 250_000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarise every site of the Geo-Wiki CSV into class counts and a mean centre.

    The CSV is read in chunks; counts and coordinate sums are added across chunks before
    the mean is taken, so a site split between chunks is counted once. Counts are annotation
    rows (duplicate annotations of a cell count twice), as in notebook 0.10.

    Args:
        csv_path: The Geo-Wiki CSV.
        chunk_rows: Rows per chunk; bounds memory use only.

    Returns:
        `(sites, class_labels)`. `sites`: one row per site with `sampleid`, `annotations`
        (rows), one `class_<class_id>` count column per class, `longitude` and `latitude`
        (mean cell centre, WGS84 degrees). `class_labels`: `class_id`, `class_name`, sorted.

    Raises:
        ValueError: On missing values, a reference year other than 2015, coordinates outside
            WGS84 ranges, or a class ID with conflicting names.

    Examples:
        >>> sites, class_labels = summarize_sites()  # doctest: +SKIP
        >>> sites.columns[:2].tolist()  # doctest: +SKIP
        ['sampleid', 'annotations']
    """
    columns = ["sampleid", "class_id", "class_name", "reference_year", "center_x", "center_y"]
    totals = pd.DataFrame()
    label_parts = []
    for chunk in pd.read_csv(csv_path, usecols=columns, chunksize=chunk_rows):
        if chunk[columns].isna().any().any():
            raise ValueError("Missing site, class, year, or coordinate values; review before summarizing")
        if not chunk.reference_year.eq(2015).all():
            raise ValueError("Unexpected reference year in the 2015 release")
        if not (chunk.center_x.between(-180, 180) & chunk.center_y.between(-90, 90)).all():
            raise ValueError("Coordinates outside WGS84 longitude/latitude ranges")

        partial = chunk.groupby("sampleid", sort=False).agg(
            annotations=("class_id", "size"),
            longitude_sum=("center_x", "sum"), latitude_sum=("center_y", "sum"),
        )
        counts = pd.crosstab(chunk.sampleid, chunk.class_id)
        counts.columns = [f"class_{class_id}" for class_id in counts.columns]
        totals = totals.add(partial.join(counts).fillna(0), fill_value=0)
        label_parts.append(chunk[["class_id", "class_name"]].drop_duplicates())

    class_labels = pd.concat(label_parts).drop_duplicates().sort_values("class_id").reset_index(drop=True)
    if class_labels.class_id.duplicated().any():
        raise ValueError("A class ID has conflicting names; review the source labels")
    sites = totals.fillna(0).rename_axis("sampleid").reset_index()
    sites["longitude"] = sites.pop("longitude_sum") / sites.annotations
    sites["latitude"] = sites.pop("latitude_sum") / sites.annotations
    count_columns = ["sampleid", "annotations"] + [column for column in sites if column.startswith("class_")]
    sites[count_columns] = sites[count_columns].astype("int64")
    return sites, class_labels


def load_site_summary(
    csv_path: Path = GEOWIKI_CSV, cache_dir: Path = SUMMARY_DIR, rebuild: bool = False, chunk_rows: int = 250_000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the site summary of `summarize_sites`, cached as two CSVs.

    Side effects: reads `site_summary.csv` and `classes.csv` from `cache_dir` if both exist
    (and `rebuild` is False); otherwise scans the full CSV and writes them.

    Args:
        csv_path: The Geo-Wiki CSV.
        cache_dir: Cache directory (notebook 0.10 uses the default).
        rebuild: Rescan the CSV even if a cache exists.
        chunk_rows: Rows per chunk for a scan.

    Returns:
        `(sites, class_labels)` as from `summarize_sites`.

    Examples:
        >>> sites, class_labels = load_site_summary()  # doctest: +SKIP
    """
    sites_path, labels_path = cache_dir / "site_summary.csv", cache_dir / "classes.csv"
    if sites_path.exists() and labels_path.exists() and not rebuild:
        return pd.read_csv(sites_path), pd.read_csv(labels_path)

    sites, class_labels = summarize_sites(csv_path, chunk_rows)
    cache_dir.mkdir(parents=True, exist_ok=True)
    sites.to_csv(sites_path, index=False)
    class_labels.to_csv(labels_path, index=False)
    return sites, class_labels


def read_label_rows(
    sampleids: list[int] | pd.Series, csv_path: Path = GEOWIKI_CSV, chunk_rows: int = 2_000_000,
) -> pd.DataFrame:
    """Read the cell label rows of selected sites from the Geo-Wiki CSV.

    The whole CSV is streamed because a site's rows are spread across the file. If a cell
    (same site and centre) was annotated more than once, the latest annotation (`timestamp`)
    is kept, as in notebook 0.07.

    Args:
        sampleids: Sites to keep.
        csv_path: The Geo-Wiki CSV.
        chunk_rows: Rows per chunk; bounds memory use only.

    Returns:
        One row per labelled cell with `sampleid` (int64), `submission_item_id`, `timestamp`,
        `class_id`, `center_x`, `center_y`, sorted by `sampleid` and `submission_item_id`.

    Examples:
        >>> rows = read_label_rows([993803])  # doctest: +SKIP
        >>> rows.sampleid.unique().tolist()  # doctest: +SKIP
        [993803]
    """
    wanted = set(int(s) for s in sampleids)
    usecols = ["sampleid", "submission_item_id", "timestamp", "class_id", "center_x", "center_y"]
    parts = [chunk[chunk.sampleid.isin(wanted)]
             for chunk in pd.read_csv(csv_path, usecols=usecols, chunksize=chunk_rows)]
    rows = pd.concat(parts, ignore_index=True).astype({"sampleid": "int64", "class_id": "int64"})
    return (rows.sort_values("timestamp")
            .drop_duplicates(["sampleid", "center_x", "center_y"], keep="last")
            .sort_values(["sampleid", "submission_item_id"])
            .reset_index(drop=True))
