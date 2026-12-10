"""Staged site stacks -> the arrays stored in the HDF5 site file (notebook 0.07, 2g).

Physical values are kept; Galileo's gap filling, NDVI and normalisation belong in the data loader.
All functions except `load_staged` are pure NumPy on a batch of sites `raw (N, bands, H, W)`
with NaN for masked pixels.

| Dataset | Shape | dtype | Content |
| --- | --- | --- | --- |
| inputs/s2, inputs/s1 | (N, H, W, T, C) | uint16 DN (0 = NoData) / float16 dB | 30-day composites |
| inputs/s2_aggregate, s1_aggregate | (N, H, W, 1, C) | as above | per-pixel median over all steps (RQ2b) |
| inputs/srtm | (N, H, W, 2) | float16 | elevation (m), slope (degrees) |
| inputs/era5, terraclimate, viirs | (N, T, C) | float32 | site mean of the valid pixels per step |
| inputs/landscan | (N, 1) | float32 | site mean |
| inputs/location | (N, 3) | float32 | Galileo `to_cartesian` of the site centre |
| quality/*_valid_frac | (N, T) or (N,) | float16 | share of valid window pixels |
| quality/s2_clear_frac | (N, T) | float16 | share of pixels with Cloud Score+ >= threshold |
| quality/{s2,s1}_{nstep,nused,days} | (N, T) | int16 / float32 | images in step, images used, days to closest |
"""

import warnings
from pathlib import Path

import numpy as np
from einops import rearrange

from tomer_peled_mgi_thesis.inputs.stack import NODATA, StackSpec

CS_CLEAR_THRESH = 0.6  # Cloud Score+ "clear" pixel (Google's suggested starting value); reporting only
NO_IMAGE_DAYS = 400  # `days` above this means only the placeholder (no image at all) -> NaN


def load_staged(paths: list[Path]) -> np.ndarray:
    """Load staged stacks as one `(N, bands, H, W)` float32 array with `NODATA` replaced by NaN.

    Args:
        paths: Staged `.npy` files, in the order wanted.

    Returns:
        The stacked array.

    Examples:
        >>> load_staged([Path("npy/1151194.npy")]).shape  # doctest: +SKIP
        (1, 603, 24, 24)
    """
    raw = np.stack([np.load(p) for p in paths])
    raw[raw == NODATA] = np.nan
    return raw


def to_cartesian(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:  # Galileo: dataset.py (changed: numpy branch only, no torch)
    """Latitude/longitude in degrees (EPSG:4326) -> x, y, z on the unit sphere, shape `(..., 3)`.

    Examples:
        >>> to_cartesian(np.array([0.0]), np.array([90.0])).round(6).tolist()
        [[0.0, 1.0, 0.0]]
    """
    assert -90 <= lat.min(), f"lat out of range ({lat.min()}). Make sure you are in EPSG:4326"
    assert 90 >= lat.max(), f"lat out of range ({lat.max()}). Make sure you are in EPSG:4326"
    assert -180 <= lon.min(), f"lon out of range ({lon.min()}). Make sure you are in EPSG:4326"
    assert 180 >= lon.max(), f"lon out of range ({lon.max()}). Make sure you are in EPSG:4326"
    # transform to radians
    lat = lat * np.pi / 180
    lon = lon * np.pi / 180
    x_np = np.cos(lat) * np.cos(lon)
    y_np = np.cos(lat) * np.sin(lon)
    z_np = np.sin(lat)
    return np.stack([x_np, y_np, z_np], axis=-1)


def take(raw: np.ndarray, spec: StackSpec, key: str) -> np.ndarray:
    """The bands of one modality key, `(N, len(bands), H, W)`.

    Examples:
        >>> spec = StackSpec()
        >>> take(np.zeros((2, len(spec.band_names), 24, 24)), spec, "SRTM").shape
        (2, 2, 24, 24)
    """
    return raw[:, [spec.band_index[b] for b in spec.modality_bands[key]]]


def to_uint16(values: np.ndarray) -> np.ndarray:
    """Round S2 digital numbers to uint16, NaN -> 0 (NoData).

    Examples:
        >>> to_uint16(np.array([12.6, np.nan, -3.0])).tolist()
        [13, 0, 0]
    """
    return np.nan_to_num(np.round(values), nan=0).clip(0, 65535).astype(np.uint16)


def pixel_inputs(raw: np.ndarray, spec: StackSpec) -> dict[str, np.ndarray]:
    """S2/S1 step composites, their all-step medians (RQ2b) and SRTM, in the stored dtypes.

    A pixel that is NaN in every step stays NoData in the aggregate.

    Args:
        raw: `(N, bands, H, W)` stacks, NaN = masked.
        spec: Stack specification.

    Returns:
        `inputs/s2`, `inputs/s1`, `inputs/s2_aggregate`, `inputs/s1_aggregate`, `inputs/srtm` (see module table).

    Examples:
        >>> spec = StackSpec()
        >>> pixel_inputs(np.ones((1, len(spec.band_names), 24, 24)), spec)["inputs/s2"].shape
        (1, 24, 24, 24, 10)
    """
    s2 = rearrange(take(raw, spec, "S2"), "n (t c) h w -> n h w t c", t=spec.n_steps)
    s1 = rearrange(take(raw, spec, "S1"), "n (t c) h w -> n h w t c", t=spec.n_steps)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # all-NaN pixels -> NaN
        s2_aggregate = np.nanmedian(s2, axis=3, keepdims=True)
        s1_aggregate = np.nanmedian(s1, axis=3, keepdims=True)
    return {
        "inputs/s2": to_uint16(s2), "inputs/s1": s1.astype(np.float16),
        "inputs/s2_aggregate": to_uint16(s2_aggregate), "inputs/s1_aggregate": s1_aggregate.astype(np.float16),
        "inputs/srtm": rearrange(take(raw, spec, "SRTM"), "n c h w -> n h w c").astype(np.float16),
    }


def site_mean_inputs(raw: np.ndarray, spec: StackSpec) -> dict[str, np.ndarray]:
    """Site means of the coarse modalities and the share of valid pixels.

    ERA5, TerraClimate and VIIRS were resampled to the 10 m window by nearest neighbour; the mean over
    the valid window pixels per step is Galileo's `np.nanmean(time_x, axis=(0, 1))`. A step without
    any valid pixel is NaN (filled by the loader as Galileo does).

    Args:
        raw: `(N, bands, H, W)` stacks, NaN = masked.
        spec: Stack specification.

    Returns:
        `inputs/{era5,terraclimate,viirs}` `(N, T, C)`, `inputs/landscan` `(N, 1)`, and
        `quality/{era5,terraclimate,viirs,landscan,srtm}_valid_frac`.

    Examples:
        >>> spec = StackSpec()
        >>> site_mean_inputs(np.ones((1, len(spec.band_names), 24, 24)), spec)["inputs/era5"].shape
        (1, 24, 2)
    """
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # all-NaN steps -> NaN
        for key, name in (("ERA5", "era5"), ("TC", "terraclimate"), ("VIIRS", "viirs")):
            px = rearrange(take(raw, spec, key), "n (t c) h w -> n t c h w", t=spec.n_steps)
            out[f"inputs/{name}"] = np.nanmean(px, axis=(3, 4)).astype(np.float32)
            out[f"quality/{name}_valid_frac"] = np.isfinite(px[:, :, 0]).mean(axis=(2, 3)).astype(np.float16)
        landscan = take(raw, spec, "LS")
        out["inputs/landscan"] = np.nanmean(landscan, axis=(2, 3)).astype(np.float32)
    out["quality/landscan_valid_frac"] = np.isfinite(landscan[:, 0]).mean(axis=(1, 2)).astype(np.float16)
    out["quality/srtm_valid_frac"] = np.isfinite(take(raw, spec, "SRTM")[:, 0]).mean(axis=(1, 2)).astype(np.float16)
    return out


def quality_arrays(raw: np.ndarray, spec: StackSpec, cs_clear_thresh: float = CS_CLEAR_THRESH) -> dict[str, np.ndarray]:
    """S2 clear-pixel share and S1/S2 availability per step.

    The availability bands are constant over the window, so they are read at the window centre.

    Args:
        raw: `(N, bands, H, W)` stacks, NaN = masked.
        spec: Stack specification.
        cs_clear_thresh: Cloud Score+ value from which a composite pixel counts as clear.

    Returns:
        `quality/s2_clear_frac` and `quality/{s2,s1}_{nstep,nused,days}`, each `(N, T)`; `days` is NaN
        where no image existed at all.

    Examples:
        >>> spec = StackSpec()
        >>> quality_arrays(np.ones((1, len(spec.band_names), 24, 24)), spec)["quality/s1_days"].shape
        (1, 24)
    """
    out = {"quality/s2_clear_frac": (take(raw, spec, "S2Q") >= cs_clear_thresh).mean(axis=(2, 3)).astype(np.float16)}
    centre = raw[:, :, spec.window_px // 2, spec.window_px // 2]
    for sensor in ("S2", "S1"):
        for field in ("nstep", "nused", "days"):
            values = centre[:, [spec.band_index[f"AVAIL_{sensor}_{t:02d}_{field}"] for t in range(spec.n_steps)]]
            if field == "days":
                out[f"quality/{sensor.lower()}_days"] = np.where(values > NO_IMAGE_DAYS, np.nan, values).astype(np.float32)
            else:
                out[f"quality/{sensor.lower()}_{field}"] = values.astype(np.int16)
    return out


def preprocess_stacks(raw: np.ndarray, lat: np.ndarray, lon: np.ndarray, spec: StackSpec,
                      cs_clear_thresh: float = CS_CLEAR_THRESH) -> dict[str, np.ndarray]:
    """All HDF5 input and quality arrays for a batch of sites.

    Args:
        raw: `(N, bands, H, W)` stacks from `load_staged`.
        lat, lon: Site centres in degrees (`sites/lat`, `sites/lon`), length N.
        spec: Stack specification.
        cs_clear_thresh: See `quality_arrays`.

    Returns:
        Dataset path -> array with first dimension N (see the module table).

    Examples:
        >>> spec = StackSpec()
        >>> arrays = preprocess_stacks(np.ones((1, len(spec.band_names), 24, 24)), np.array([0.0]), np.array([0.0]), spec)
        >>> arrays["inputs/location"].tolist()
        [[1.0, 0.0, 0.0]]
    """
    return {**pixel_inputs(raw, spec), **site_mean_inputs(raw, spec),
            "inputs/location": to_cartesian(lat, lon).astype(np.float32),
            **quality_arrays(raw, spec, cs_clear_thresh)}
