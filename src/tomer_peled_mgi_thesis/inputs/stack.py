"""One stacked Earth Engine image per site: all modalities, all 30-day steps (notebook 0.07, 2d-2e).

`StackSpec` holds the study window and site window; everything else (steps, band names, the
memory-limit split plan) is derived from it, so the download and the preprocessing always agree
on the band layout.
"""

from dataclasses import dataclass
from datetime import date, timedelta
from functools import cached_property

import ee
import numpy as np

from tomer_peled_mgi_thesis import config
from tomer_peled_mgi_thesis.inputs import galileo_ee as g
from tomer_peled_mgi_thesis.targets.grid import PIXEL_M, WINDOW_PX

NODATA = -9999.0  # masked pixels in the downloaded float stack; NaN after loading
PAD_DAYS = 31  # Galileo eo.create_ee_image pads the S1/S2/static date ranges by 31 days
STATIC_KEYS = ("SRTM", "LS")
S2_KEYS, S1_KEYS = ("S2", "S2Q", "AVAIL_S2"), ("S1", "AVAIL_S1")
AVAIL_FIELDS = ("nstep", "nused", "days")


@dataclass(frozen=True)
class StackSpec:
    """Study window, time binning and site window of the input stack.

    Defaults are the project's (config: 2015-07-01 to 2017-07-01, 30-day steps -> 24 steps; grid:
    24 x 24 px of 10 m).

    Examples:
        >>> spec = StackSpec()
        >>> spec.n_steps, spec.step_starts[1].isoformat()
        (24, '2015-07-31')
        >>> len(spec.band_names)
        603
    """

    start_date: date = config.DATA_START_DATE
    end_date: date = config.DATA_END_DATE
    days_per_step: int = config.DAYS_PER_TIMESTEP
    window_px: int = WINDOW_PX
    pixel_m: float = PIXEL_M

    @cached_property
    def step_starts(self) -> list[date]:
        """Start date of every full step in [start_date, end_date) (Galileo eo.create_ee_image loop)."""
        starts, cur = [], self.start_date
        while cur + timedelta(days=self.days_per_step) <= self.end_date:
            starts.append(cur)
            cur += timedelta(days=self.days_per_step)
        return starts

    @property
    def n_steps(self) -> int:
        """Number of steps."""
        return len(self.step_starts)

    @property
    def galileo_months(self) -> np.ndarray:
        """Month index (0 = January) per step, as Galileo's dataset.month_array_from_file."""
        first = self.start_date.month - 1
        return np.fmod(np.arange(first, first + self.n_steps), 12)

    @cached_property
    def modality_bands(self) -> dict[str, list[str]]:
        """Band names per modality key, t-major then band (Galileo's interleaved order)."""
        steps = [f"{t:02d}" for t in range(self.n_steps)]
        per_step = lambda prefix, bands: [f"{prefix}_{s}_{b}" for s in steps for b in bands]
        return {
            "S2": per_step("S2", g.S2_BANDS),
            "S2Q": per_step("S2", [g.CSP_SCORE_BAND]),
            "S1": per_step("S1", g.S1_BANDS),
            "ERA5": per_step("ERA5", g.ERA5_BANDS),
            "TC": per_step("TC", g.TC_BANDS),
            "VIIRS": per_step("VIIRS", g.VIIRS_BANDS),
            "SRTM": [f"SRTM_{b}" for b in g.SRTM_BANDS],
            "LS": [f"LS_{b}" for b in g.LANDSCAN_BANDS],
            "AVAIL_S2": per_step("AVAIL_S2", AVAIL_FIELDS),
            "AVAIL_S1": per_step("AVAIL_S1", AVAIL_FIELDS),
        }

    @cached_property
    def band_names(self) -> list[str]:
        """All band names of the full stack, in download order."""
        return [b for names in self.modality_bands.values() for b in names]

    @cached_property
    def band_index(self) -> dict[str, int]:
        """Band name -> position in `band_names`."""
        return {b: i for i, b in enumerate(self.band_names)}


def bands_for(spec: StackSpec, keys, steps) -> dict[str, list[str]]:
    """Band names per modality key, restricted to `steps` (static modalities keep all their bands).

    Args:
        spec: Stack specification.
        keys: Modality keys (`StackSpec.modality_bands` keys).
        steps: Step indices.

    Returns:
        Key -> band names, in stack order.

    Examples:
        >>> bands_for(StackSpec(), ["S1", "SRTM"], [0])
        {'S1': ['S1_00_VV', 'S1_00_VH'], 'SRTM': ['SRTM_elevation', 'SRTM_slope']}
    """
    tags = {f"_{t:02d}_" for t in steps}
    return {k: [b for b in spec.modality_bands[k] if k in STATIC_KEYS or any(tag in b for tag in tags)]
            for k in spec.modality_bands if k in set(keys)}


def split_plan(spec: StackSpec) -> list[tuple[tuple[str, ...], range]]:
    """Smaller images for sites where Earth Engine runs out of memory on the full stack.

    Six parts: S2 and S1 per half of the steps, climate (all steps) and static. The memory limit
    concerns the whole image description (sites with 400+ S2 scenes), so each part is built only
    from what it needs.

    Args:
        spec: Stack specification.

    Returns:
        `(modality keys, step indices)` per part.

    Examples:
        >>> len(split_plan(StackSpec()))
        6
    """
    n = spec.n_steps
    halves = [range(0, n // 2), range(n // 2, n)]
    return ([(S2_KEYS, h) for h in halves] + [(S1_KEYS, h) for h in halves]
            + [(("ERA5", "TC", "VIIRS"), range(n)), (STATIC_KEYS, range(n))])


def availability_bands(prefix: str, imcol: ee.ImageCollection, used: ee.ImageCollection,
                       start: date, end: date) -> ee.Image:  # new
    """Constant bands: images inside the step, real images used, days from the step midpoint to the closest used image.

    `days` is ~30,000 if only the placeholder was available.

    Args:
        prefix: Band name prefix, e.g. `AVAIL_S2_03`.
        imcol: The site's padded collection (incl. placeholder).
        used: The images the composite was made from (with `dateDist`).
        start, end: Step start and end.

    Returns:
        A 3-band float image named `{prefix}_nstep`, `_nused`, `_days`.

    Examples:
        >>> availability_bands("AVAIL_S1_00", vv, used, date(2015, 7, 1), date(2015, 7, 31))  # doctest: +SKIP
    """
    n_step = imcol.filter(g.real_images()).filterDate(g.date_to_string(start), g.date_to_string(end)).size()
    n_used = used.filter(g.real_images()).size()
    days = ee.Number(used.aggregate_min("dateDist")).divide(86_400_000)
    return ee.Image.constant([n_step, n_used, days]).toFloat().rename([f"{prefix}_{k}" for k in AVAIL_FIELDS])


def build_site_image(region: ee.Geometry, spec: StackSpec, keys=None, steps=None) -> ee.Image:  # Galileo: eo.create_ee_image (changed)
    """Stack modalities `keys` for steps `steps` as one float image, masked pixels set to `NODATA`.

    With the defaults this is the full stack with band names `spec.band_names`. Only the collections
    the requested modalities need are built, so a partial image is also a smaller computation.
    Changes to Galileo's create_ee_image: `ee.Image.cat` with readable names instead of
    iterate/combine_bands (same t-major order), one padded S2 collection per site (closest-scene
    fallback), extra Cloud Score+ and availability bands, and `unmask(NODATA)`.

    Args:
        region: Site window (`site_region`), used by `filterBounds`.
        spec: Stack specification.
        keys: Modality keys; None = all.
        steps: Step indices; None = all.

    Returns:
        The stacked image (not computed until requested).

    Examples:
        >>> image = build_site_image(site_region(32733, 712_275.0, 9_100_075.0, StackSpec()), StackSpec())  # doctest: +SKIP
    """
    keys = set(spec.modality_bands if keys is None else keys)
    steps = set(range(spec.n_steps) if steps is None else steps)
    need_s2, need_s1 = bool(keys & set(S2_KEYS)), bool(keys & set(S1_KEYS))
    pad_start = spec.start_date - timedelta(days=PAD_DAYS)
    pad_end = spec.end_date + timedelta(days=PAD_DAYS)
    if need_s1:
        vv_imcol, vh_imcol = g.get_s1_image_collection(region, pad_start, pad_end)
    if "TC" in keys:
        tc_imcol = g.get_terraclim_image_collection(region, spec.start_date, spec.end_date)
    if need_s2:  # changed: one padded S2 collection per site (as for S1) for the closest-date fallback
        s2_imcol = g.get_s2_image_collection(region, pad_start, pad_end)

    parts = {k: [] for k in spec.modality_bands}
    for t, cur_date in enumerate(spec.step_starts):
        if t not in steps:
            continue
        cur_end_date = cur_date + timedelta(days=spec.days_per_step)
        if need_s2:
            s2, s2_used = g.get_single_s2_image(region, cur_date, cur_end_date, s2_imcol)
            parts["S2"].append(s2.select(g.S2_BANDS))
            parts["S2Q"].append(s2.select(g.CSP_SCORE_BAND))
            parts["AVAIL_S2"].append(availability_bands(f"AVAIL_S2_{t:02d}", s2_imcol, s2_used, cur_date, cur_end_date))
        if need_s1:
            s1, s1_used = g.get_single_s1_image(region, cur_date, cur_end_date, vv_imcol, vh_imcol)
            parts["S1"].append(s1)
            parts["AVAIL_S1"].append(availability_bands(f"AVAIL_S1_{t:02d}", vv_imcol, s1_used, cur_date, cur_end_date))
        if "ERA5" in keys:
            parts["ERA5"].append(g.get_single_era5_image(region, cur_date, cur_end_date))
        if "TC" in keys:
            parts["TC"].append(g.get_single_terraclimate_image(region, cur_date, cur_end_date, tc_imcol))
        if "VIIRS" in keys:
            parts["VIIRS"].append(g.get_single_viirs_image(region, cur_date, cur_end_date))
    if "SRTM" in keys:
        parts["SRTM"] = [g.get_single_srtm_image(region, pad_start, pad_end)]
    if "LS" in keys:
        parts["LS"] = [g.get_single_landscan_image(region, pad_start, pad_end)]

    names = bands_for(spec, keys, steps)
    stacked = ee.Image.cat([ee.Image.cat(parts[k]).rename(names[k]) for k in names])
    return stacked.toFloat().unmask(NODATA)  # new: masked pixels -> NODATA in the numeric download


def site_region(epsg: int, x_min: float, y_max: float, spec: StackSpec) -> ee.Geometry:
    """The site window as an Earth Engine rectangle in the site's UTM CRS (for `filterBounds`).

    Args:
        epsg: UTM EPSG code of the site (`sites/epsg`).
        x_min, y_max: Window top-left corner in metres (`sites/x_min`, `sites/y_max`).
        spec: Stack specification (window size).

    Returns:
        A planar rectangle.

    Examples:
        >>> site_region(32733, 712_275.0, 9_100_075.0, StackSpec())  # doctest: +SKIP
    """
    size = spec.window_px * spec.pixel_m
    return ee.Geometry.Rectangle([x_min, y_max - size, x_min + size, y_max], f"EPSG:{epsg}", False)


def site_request_grid(epsg: int, x_min: float, y_max: float, spec: StackSpec) -> dict:
    """`computePixels` grid: the window's affine transform on the site's UTM 10 m grid.

    Args:
        epsg: UTM EPSG code of the site.
        x_min, y_max: Window top-left corner in metres.
        spec: Stack specification (window size, pixel size).

    Returns:
        The `grid` part of a computePixels request.

    Examples:
        >>> site_request_grid(32733, 712_275.0, 9_100_075.0, StackSpec())["crsCode"]
        'EPSG:32733'
    """
    return {"dimensions": {"width": spec.window_px, "height": spec.window_px},
            "affineTransform": {"scaleX": spec.pixel_m, "shearX": 0, "translateX": x_min,
                                "shearY": 0, "scaleY": -spec.pixel_m, "translateY": y_max},
            "crsCode": f"EPSG:{epsg}"}
