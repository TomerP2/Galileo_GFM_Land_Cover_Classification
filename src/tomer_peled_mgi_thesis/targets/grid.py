"""Per-site pixel grid: UTM zone, window origin and the label raster of a reference site.

Reference cells (Geo-Wiki, later WorldCover) lie on the 10 m UTM grid, which is also the
Sentinel-2 grid. Each site gets a square window of `window_px` pixels: the labelled cells
plus `context_px` unlabelled pixels on each side. The stored grid (EPSG code and the
window's top-left corner) is what the input download requests later.
"""

from functools import lru_cache

import numpy as np
import pandas as pd
from pyproj import Transformer

WINDOW_PX = 24  # 10 labelled pixels + 2 x 7 context; divisible by Galileo patch sizes 2, 4, 8
CONTEXT_PX = 7
PIXEL_M = 10


@lru_cache(maxsize=None)
def _utm_transformer(epsg: int) -> Transformer:
    """Return a cached WGS84 (lon, lat) -> UTM transformer; building one per site is slow."""
    return Transformer.from_crs(4326, epsg, always_xy=True)


def site_grid(
    cells: pd.DataFrame, window_px: int = WINDOW_PX, context_px: int = CONTEXT_PX, pixel_m: float = PIXEL_M,
) -> dict:
    """Find a site's UTM grid and window, and rasterise its cell labels.

    The cell centres are projected to the UTM zone of the site's mean longitude and to both
    neighbouring zones; the zone in which the centres fall best on the `pixel_m` grid wins
    (Sentinel-2 tiles overlap zone borders). The window's top-left corner is the top-left
    labelled cell corner moved `context_px` pixels up and left.

    Args:
        cells: Label rows of one site with `center_x` (longitude), `center_y` (latitude),
            both WGS84 degrees, and an integer `class_id` (> 0).
        window_px: Window edge in pixels.
        context_px: Unlabelled context pixels on each side of the labelled cells.
        pixel_m: Pixel size in metres.

    Returns:
        Dict with `epsg` (UTM EPSG code), window top-left corner `x_min`, `y_max` (metres in
        that CRS), `grid_residual_m` (RMS offset of the centres from the pixel centres;
        0 = perfect fit), site centre `lat`/`lon` (mean of the cell centres), `labels`
        (uint16 [window_px, window_px] of `class_id`, 0 = unlabelled), `n_labelled`
        (cells inside the window) and `n_outside` (cells that fell outside it).

    Examples:
        >>> t = Transformer.from_crs(32631, 4326, always_xy=True)
        >>> e, n = np.meshgrid(500005 + 10 * np.arange(10), 1000095 - 10 * np.arange(10))
        >>> lon, lat = t.transform(e.ravel(), n.ravel())
        >>> g = site_grid(pd.DataFrame({"center_x": lon, "center_y": lat, "class_id": 3024}))
        >>> g["epsg"], g["x_min"], g["y_max"], g["n_labelled"]
        (32631, 499930.0, 1000170.0, 100)
        >>> int(g["labels"][7, 7]), int(g["labels"][6, 7])
        (3024, 0)
    """
    lon, lat = float(cells.center_x.mean()), float(cells.center_y.mean())
    zone0 = int((lon + 180) // 6) + 1
    best = None
    for zone in (zone0 - 1, zone0, zone0 + 1):
        epsg = (32600 if lat >= 0 else 32700) + zone
        e, n = _utm_transformer(epsg).transform(cells.center_x.to_numpy(), cells.center_y.to_numpy())
        offset = np.concatenate([(e - pixel_m / 2) % pixel_m, (n - pixel_m / 2) % pixel_m])
        residual = float(np.sqrt(np.mean(np.minimum(offset, pixel_m - offset) ** 2)))
        if best is None or residual < best[0]:
            best = (residual, epsg, e, n)
    residual, epsg, e, n = best

    # Window corner on the pixel grid, context_px pixels outside the labelled cells.
    x_min = np.round((e.min() - pixel_m / 2) / pixel_m) * pixel_m - context_px * pixel_m
    y_max = np.round((n.max() + pixel_m / 2) / pixel_m) * pixel_m + context_px * pixel_m
    col = np.floor((e - x_min) / pixel_m).astype(int)
    row = np.floor((y_max - n) / pixel_m).astype(int)
    inside = (row >= 0) & (row < window_px) & (col >= 0) & (col < window_px)
    labels = np.zeros((window_px, window_px), np.uint16)
    labels[row[inside], col[inside]] = cells.class_id.to_numpy()[inside]
    return dict(epsg=epsg, x_min=float(x_min), y_max=float(y_max), grid_residual_m=residual, lat=lat, lon=lon,
                labels=labels, n_labelled=int(inside.sum()), n_outside=int((~inside).sum()))


def site_grids(
    label_rows: pd.DataFrame, sampleids: list[int] | np.ndarray,
    window_px: int = WINDOW_PX, context_px: int = CONTEXT_PX, pixel_m: float = PIXEL_M,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Apply `site_grid` to many sites and return a grid table and stacked label rasters.

    Args:
        label_rows: Label rows of all sites with `sampleid`, `center_x`, `center_y`, `class_id`
            (as from `geowiki.read_label_rows`).
        sampleids: Sites to grid, in the output order. Every ID must have label rows.
        window_px: Window edge in pixels.
        context_px: Context pixels on each side.
        pixel_m: Pixel size in metres.

    Returns:
        `(grids, labels)`: a frame with one row per site in `sampleids` order (`sampleid` and
        every scalar of `site_grid`) and a uint16 array [n_sites, window_px, window_px] of
        source class IDs (0 = unlabelled).

    Examples:
        >>> grids, labels = site_grids(rows, [993803, 995803])  # doctest: +SKIP
        >>> labels.shape  # doctest: +SKIP
        (2, 24, 24)
    """
    by_site = {sid: site_grid(cells, window_px, context_px, pixel_m)
               for sid, cells in label_rows.groupby("sampleid", sort=False)}
    results = [by_site[sid] for sid in sampleids]
    labels = np.stack([r.pop("labels") for r in results])
    grids = pd.DataFrame(results)
    grids.insert(0, "sampleid", np.asarray(sampleids))
    return grids, labels
