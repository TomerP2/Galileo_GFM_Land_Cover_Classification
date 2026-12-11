"""Galileo's Earth Engine functions per modality, as used in notebook 0.07.

Copied from `src/data/earthengine/` of the Galileo repository
(https://github.com/nasaharvest/galileo, MIT licence) at commit `GALILEO_COMMIT`. Galileo's package
cannot be imported here (it needs torch), and several functions are changed.

Marking convention (same as notebook 0.07):
- `# Galileo: <file> (verbatim)`: same code and logic; type hints, `# type: ignore` markers and a
  few long comments dropped, a docstring added.
- `# Galileo: <file> (changed)`: every edited line carries `# changed: <reason>`.
- `# new`: written for this project.
Code without a `Galileo:` marker is this project's own. Notebook 0.07, section 1, lists all
deviations and why they were made.

The placeholder images are functions (not module constants as in 0.07) because Earth Engine objects
cannot be built before `ee.Initialize`.
"""

from datetime import date, timedelta

import ee

GALILEO_COMMIT = "0f0b5b95ac81acef4b74cf4686dc877202f4541b"


# ---------------- Galileo: utils.py ----------------
def date_to_string(input_date) -> str:  # Galileo: utils.py (verbatim)
    """Format a date as `YYYY-MM-DD`; strings pass through.

    Examples:
        >>> date_to_string(date(2015, 7, 1))
        '2015-07-01'
    """
    if isinstance(input_date, str):
        return input_date
    else:
        assert isinstance(input_date, date)
        return input_date.strftime("%Y-%m-%d")


def get_closest_dates(mid_date: date, imcol: ee.ImageCollection) -> ee.ImageCollection:  # Galileo: utils.py (verbatim)
    """Keep images within 15 days of `mid_date`, or else only the closest one(s).

    Sets `dateDist` (ms from `mid_date`) on every kept image.

    Examples:
        >>> get_closest_dates(date(2015, 7, 16), collection)  # doctest: +SKIP
    """
    fifteen_days_in_ms = 1296000000

    mid_date_ee = ee.Date(date_to_string(mid_date))
    # first, order by distance from mid_date
    from_mid_date = imcol.map(
        lambda image: image.set(
            "dateDist",
            ee.Number(image.get("system:time_start")).subtract(mid_date_ee.millis()).abs(),
        )
    )
    from_mid_date = from_mid_date.sort("dateDist", opt_ascending=True)

    # no matter what, we take the first element in the image collection
    # and we add 1 to ensure the less_than condition triggers
    max_diff = ee.Number(from_mid_date.first().get("dateDist")).max(ee.Number(fifteen_days_in_ms))

    kept_images = from_mid_date.filterMetadata("dateDist", "not_greater_than", max_diff)
    return kept_images


def get_monthly_data(collection, bands, region, start_date, unmask=False) -> ee.Image:  # Galileo: utils.py (changed)
    """Mean of a monthly collection over the calendar month of `start_date`, as float.

    Examples:
        >>> get_monthly_data(ERA5_COLLECTION, ERA5_BANDS, region, date(2015, 7, 1))  # doctest: +SKIP
    """
    # Images are associated with the first day of the month, so the calendar month of start_date is used
    # (see Galileo's comment in utils.py).
    month, year = start_date.month, start_date.year
    start = date(year, month, 1)
    # first day of next month
    end = (date(year, month, 1) + timedelta(days=32)).replace(day=1)

    if (date.today().replace(day=1) - end) < timedelta(days=32):
        raise ValueError(f"Cannot get data for range {start} - {end}, please set an earlier end date")
    dates = ee.DateRange(date_to_string(start), date_to_string(end))
    startDate = ee.DateRange(dates).start()
    endDate = ee.DateRange(dates).end()

    imcol = ee.ImageCollection(collection).filterDate(startDate, endDate).filterBounds(region).select(bands)
    if unmask:
        imcol = imcol.map(lambda x: x.unmask(0))

    # there should only be one timestep per daterange, so a mean shouldn't change the values
    return imcol.mean().toFloat()  # changed: toDouble -> toFloat (GEE export best practice)


def placeholder_image(bands: list[str], properties: dict) -> ee.Image:  # new
    """Fully masked stand-in for an empty collection, dated 2100 so it is only used if nothing else exists.

    Args:
        bands: Band names of the collection it stands in for.
        properties: Extra image properties the collection's filters/sorts need.

    Returns:
        A float image with all pixels masked.

    Examples:
        >>> placeholder_image(["VV", "VH"], {"orbitProperties_pass": "NONE"})  # doctest: +SKIP
    """
    far_future = ee.Date("2100-01-01").millis()
    return (ee.Image.constant([0] * len(bands)).rename(bands).toFloat().updateMask(ee.Image(0))
            .set({"system:time_start": far_future, **properties}))


def real_images() -> ee.Filter:  # new
    """Filter that excludes the placeholder images (dated 2100).

    Returns:
        An `ee.Filter` on `system:time_start`.

    Examples:
        >>> collection.filter(real_images()).size()  # doctest: +SKIP
    """
    return ee.Filter.lt("system:time_start", ee.Date("2090-01-01").millis())


# ---------------- Galileo: s2.py (changed: Cloud Score+ instead of Galileo's own cloud/shadow score) ----------------
S2_COLLECTION = "COPERNICUS/S2_HARMONIZED"  # Galileo: image_collection
# changed: Galileo's cloud/shadow settings (cloudThresh, cloudHeights, irSumThresh, ndviThresh, erodePixels,
# dilationPixels) and functions (rescale, computeS2CloudScore, projectShadows, computeQualityScore, dilatedErossion)
# are not used: the per-pixel quality score comes from Cloud Score+ (comparison: notebook 0.08)
CSP_COLLECTION = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"  # new
CSP_SCORE_BAND = "cs"  # new: 0 = not clear, 1 = clear (cloud, shadow and haze count as not clear)
ALL_S2_BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12"]
S2_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]  # removed B1, B9, B10
S2_SHIFT_VALUES = [float(0.0)] * len(S2_BANDS)
S2_DIV_VALUES = [float(1e4)] * len(S2_BANDS)


def s2_placeholder() -> ee.Image:  # new
    """Masked S2 stand-in (bands + Cloud Score+ band), 100 % cloudy so it sorts last."""
    return placeholder_image(S2_BANDS + [CSP_SCORE_BAND], {"CLOUDY_PIXEL_PERCENTAGE": 100})


def get_s2_image_collection(region, start_date, end_date) -> ee.ImageCollection:  # new, mirrors get_s1_image_collection
    """All S2 scenes of the padded period over `region`, each with its Cloud Score+ band, plus the placeholder.

    Cloud Score+ is linked before the placeholder is merged, because merge renames `system:index` (the
    link key). A scene without a Cloud Score+ image keeps its bands and gets a masked `cs` band.

    Examples:
        >>> get_s2_image_collection(region, date(2015, 5, 31), date(2017, 8, 1))  # doctest: +SKIP
    """
    s2 = ee.ImageCollection(S2_COLLECTION).filterDate(date_to_string(start_date), date_to_string(end_date))
    s2 = s2.filterBounds(region).linkCollection(ee.ImageCollection(CSP_COLLECTION), [CSP_SCORE_BAND])
    return s2.merge(s2_placeholder())


def get_single_s2_image(region, start_date, end_date, s2_imcol) -> tuple[ee.Image, ee.ImageCollection]:  # Galileo: s2.py (changed)
    """S2 composite of one step: per pixel the scene with the highest Cloud Score+.

    Returns:
        `(composite, used_scenes)`: composite bands `S2_BANDS + ["cs"]` as float; the scenes it chose from.

    Examples:
        >>> get_single_s2_image(region, date(2015, 7, 1), date(2015, 7, 31), s2_imcol)  # doctest: +SKIP
    """
    # changed: scenes chosen with Galileo's get_closest_dates (as for S1) instead of filterDate(step), so an empty
    # step falls back to the closest scenes (proposal); s2_imcol is the padded per-site collection
    mid_date = start_date + ((end_date - start_date) / 2)
    imgC = get_closest_dates(mid_date, s2_imcol)

    imgC = (
        imgC  # changed: .map(lambda x: x.clip(region)) removed (GEE best practice; the request grid bounds the area)
        # changed: .set("ROI"), computeS2CloudScore, projectShadows and computeQualityScore replaced by the linked
        # Cloud Score+ band; only the needed bands are kept
        .map(lambda x: x.select(S2_BANDS + [CSP_SCORE_BAND]))
        .sort("CLOUDY_PIXEL_PERCENTAGE")
    )

    # changed: also keep the Cloud Score+ band (quality reporting); toDouble -> toFloat (best practice)
    cloudFree = mergeCollection(imgC).select(S2_BANDS + [CSP_SCORE_BAND]).toFloat()
    return cloudFree, imgC  # changed: also return the used scenes (availability counts)


def mergeCollection(imgC):  # Galileo: s2.py (changed)
    """Per-pixel quality mosaic on the Cloud Score+ band."""
    return imgC.qualityMosaic(CSP_SCORE_BAND)  # changed: "cloudShadowScore" -> Cloud Score+ "cs"


# ---------------- Galileo: s1.py ----------------
S1_COLLECTION = "COPERNICUS/S1_GRD"  # Galileo: image_collection
S1_BANDS = ["VV", "VH"]
# EarthEngine estimates Sentinel-1 values range from -50 to 1
S1_SHIFT_VALUES = [25.0, 25.0]
S1_DIV_VALUES = [25.0, 25.0]


def s1_placeholder() -> ee.Image:  # new
    """Masked S1 stand-in with an orbit direction no real image has."""
    return placeholder_image(S1_BANDS, {"orbitProperties_pass": "NONE"})


def get_s1_image_collection(region, start_date, end_date):  # Galileo: s1.py (changed)
    """IW VV and VH collections of one orbit direction, each plus the placeholder.

    The orbit direction is the one with the most IW scenes with VV over the region. Galileo took the
    direction of the first scene before filtering for IW, so where that scene came from an Extra Wide
    swath pass (common over coasts, e.g. southern South Africa) no usable scene was left
    (notebook 0.13).

    Examples:
        >>> vv, vh = get_s1_image_collection(region, date(2015, 5, 31), date(2017, 8, 1))  # doctest: +SKIP
    """
    dates = ee.DateRange(date_to_string(start_date), date_to_string(end_date))

    startDate = ee.DateRange(dates).start()
    endDate = ee.DateRange(dates).end()

    s1 = (ee.ImageCollection(S1_COLLECTION).filterDate(startDate, endDate).filterBounds(region)
          .filter(ee.Filter.eq("instrumentMode", "IW")))  # changed: IW filter before the orbit is chosen

    # different areas have either ascending, descending coverage or both.
    # https://sentinel.esa.int/web/sentinel/missions/sentinel-1/observation-scenario
    # we want the coverage to be consistent (so don't want to take both) but also want to
    # take whatever is available
    placeholder = s1_placeholder()  # new
    # changed: the orbit direction with the most IW VV scenes instead of that of the first scene (any mode)
    counts = s1.filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV")).aggregate_histogram("orbitProperties_pass")  # changed
    passes, n_scenes = counts.keys(), counts.values()  # changed
    most = ee.Algorithms.If(passes.size().gt(0), passes.get(n_scenes.indexOf(n_scenes.reduce(ee.Reducer.max()))), "NONE")  # changed
    orbit = s1.filter(ee.Filter.eq("orbitProperties_pass", most))  # changed: IW filter moved up

    return (  # changed: placeholder merged in so get_closest_dates never sees an empty collection
        orbit.filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV")).merge(placeholder),
        orbit.filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH")).merge(placeholder),
    )


def get_single_s1_image(region, start_date, end_date, vv_imcol, vh_imcol) -> tuple[ee.Image, ee.ImageCollection]:  # Galileo: s1.py (changed)
    """S1 median composite (VV, VH) of the images closest to the step midpoint.

    Returns:
        `(composite, used_vv_images)`.

    Examples:
        >>> get_single_s1_image(region, date(2015, 7, 1), date(2015, 7, 31), vv, vh)  # doctest: +SKIP
    """
    mid_date = start_date + ((end_date - start_date) / 2)

    kept_vv = get_closest_dates(mid_date, vv_imcol)
    kept_vh = get_closest_dates(mid_date, vh_imcol)

    composite = ee.Image.cat(
        [
            kept_vv.select("VV").median(),
            kept_vh.select("VH").median(),
        ]
    )  # changed: .clip(region) removed (GEE best practice)

    # rename to the bands
    final_composite = composite.select(S1_BANDS).toFloat()  # changed: toFloat (best practice)
    return final_composite, kept_vv  # changed: also return the used VV images (availability counts)


# ---------------- Galileo: srtm.py ----------------
SRTM_COLLECTION = "USGS/SRTMGL1_003"
SRTM_BANDS = ["elevation", "slope"]
# visually gauged 90th percentile from https://github.com/nasaharvest/lem/blob/main/notebooks/exploratory_data_analysis.ipynb
SRTM_SHIFT_VALUES = [0.0, 0.0]
SRTM_DIV_VALUES = [2000.0, 50.0]


def get_single_srtm_image(region, start_date, end_date) -> ee.Image:  # Galileo: srtm.py (changed)
    """SRTM elevation (m) and slope (degrees) as float."""
    elevation = ee.Image(SRTM_COLLECTION).select(SRTM_BANDS[0])  # changed: .clip(region) removed (no slope edge artefact)
    slope = ee.Terrain.slope(elevation)
    together = ee.Image.cat([elevation, slope]).toFloat()  # changed: toDouble -> toFloat
    return together


# ---------------- Galileo: era5.py ----------------
ERA5_COLLECTION = "ECMWF/ERA5_LAND/MONTHLY_AGGR"
ERA5_BANDS = ["temperature_2m", "total_precipitation_sum"]
# for temperature, shift to celcius and then divide by 35 based on notebook (ranges from) 37 to -22 degrees celcius
ERA5_SHIFT_VALUES = [-272.15, 0.0]
ERA5_DIV_VALUES = [35.0, 0.03]


def get_single_era5_image(region, start_date, end_date) -> ee.Image:  # Galileo: era5.py (verbatim)
    """ERA5-Land monthly temperature (K) and precipitation (m) of the month of `start_date`."""
    return get_monthly_data(ERA5_COLLECTION, ERA5_BANDS, region, start_date)


# ---------------- Galileo: terraclimate.py ----------------
TC_COLLECTION = "IDAHO_EPSCOR/TERRACLIMATE"
TC_BANDS = ["def", "soil", "aet"]
TC_SHIFT_VALUES = [0.0, 0.0, 0.0]
TC_DIV_VALUES = [4548, 8882, 2000]


def get_terraclim_image_collection(region, start_date, end_date) -> ee.ImageCollection:  # Galileo: terraclimate.py (verbatim)
    """TerraClimate images between the two dates over `region`."""
    dates = ee.DateRange(date_to_string(start_date), date_to_string(end_date))

    startDate = ee.DateRange(dates).start()
    endDate = ee.DateRange(dates).end()

    return ee.ImageCollection(TC_COLLECTION).filterDate(startDate, endDate).filterBounds(region)


def get_single_terraclimate_image(region, start_date, end_date, tc_imcol) -> ee.Image:  # Galileo: terraclimate.py (changed)
    """TerraClimate image closest to the step midpoint (raw GEE units, masked pixels kept masked)."""
    mid_date = start_date + ((end_date - start_date) / 2)

    # most of the time this should be within the month. If terraclim has not been
    # updated yet this will just yield the most recent data.
    kept_tc = get_closest_dates(mid_date, tc_imcol).first().select(TC_BANDS)  # changed: .clip(region) removed
    # changed: kept_tc.unmask(0) moved to the loader, so masked pixels can be counted
    return kept_tc.toFloat()  # changed: toDouble -> toFloat


# ---------------- Galileo: viirs.py ----------------
VIIRS_COLLECTION = "NOAA/VIIRS/DNB/MONTHLY_V1/VCMCFG"
VIIRS_BANDS = ["avg_rad"]
VIIRS_SHIFT_VALUES = [0.0]
# visually checked - this seems much more reasonable than the GEE estimate
VIIRS_DIV_VALUES = [100]


def get_single_viirs_image(region, start_date, end_date) -> ee.Image:  # Galileo: viirs.py (changed)
    """VIIRS monthly average radiance of the month of `start_date` (masked pixels kept masked)."""
    # changed: Galileo's October 2023 / latest-date workarounds removed (not relevant for 2015-2017)
    # changed: unmask=True -> False; the unmask(0) is applied in the loader so masked pixels can be counted
    return get_monthly_data(VIIRS_COLLECTION, VIIRS_BANDS, region, start_date, unmask=False)


# ---------------- Galileo: landscan.py ----------------
LANDSCAN_COLLECTION = "projects/sat-io/open-datasets/ORNL/LANDSCAN_GLOBAL"
LANDSCAN_BANDS = ["b1"]
# LANDSCAN values range from approximately 0 to 185000 in 2022
LANDSCAN_SHIFT_VALUES = [92500]
LANDSCAN_DIV_VALUES = [92500]


def get_single_landscan_image(region, start_date, end_date) -> ee.Image:  # Galileo: landscan.py (changed)
    """Mean of the LandScan images between the two dates (people per ~1 km cell; ocean masked)."""
    # changed: Galileo's warning for dates after 2022 removed (not relevant for 2015-2017)
    ls_collection = (
        ee.ImageCollection(LANDSCAN_COLLECTION)
        .filterDate(ee.DateRange(str(start_date), str(end_date)))
        .select(LANDSCAN_BANDS)
        # reduce to a single image
        .mean()
        # changed: .unmask(0) (ocean values) moved to the loader so masked pixels can be counted
    )
    return ls_collection.toFloat()  # changed: toDouble -> toFloat
