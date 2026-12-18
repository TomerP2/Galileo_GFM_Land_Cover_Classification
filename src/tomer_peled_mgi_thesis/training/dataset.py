"""HDF5 site file -> Galileo inputs: site selection, gap filling, NDVI, normalisation, masks and augmentation.

The site file stores physical values (notebook 0.11, section 7); Galileo's gap filling, NDVI and normalisation
are applied here, per site, as in Galileo's own `src/data/dataset.py`:

- Sentinel-2 (0 = NoData), Sentinel-1 and SRTM: missing pixels are filled with Galileo's `_fillna` (band mean);
  NDVI is computed from B8 and B4 after filling.
- ERA5: a step without valid pixels gets the band mean over the other steps. TerraClimate, VIIRS, LandScan:
  Galileo unmasks these to 0 in Earth Engine before averaging, i.e. value x share of valid pixels (NaN -> 0).
- Location is stored as Galileo's unit-sphere coordinates; months are the stored `galileo_months`.
- Galileo's `Normalizer` (std mode: `(x - (mean - 2 std)) / (4 std)`) with the pretraining statistics.
- Unused modalities, Dynamic World and WorldCereal (never used) are masked (mask = 1), so Galileo drops their
  tokens. A yearly composite (RQ2b) sits at step 0 with that modality masked at all other steps, because all
  space-time and time inputs share one time axis.
- Target: the inner labelled block of `labels/class`; classes 1-7 -> 0-6 and 0 ("Not sure") -> -1 (ignored).

Galileo's own `construct_galileo_input` is not used: it passes the normalisation dict with string keys, which its
`Normalizer` skips, so the std normalisation would silently not be applied; `load_normalization_values` (int keys)
is used instead.
"""

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from einops import repeat
from torch.utils.data import Dataset

from tomer_peled_mgi_thesis import single_file_galileo as sfg
from tomer_peled_mgi_thesis.h5store import read_sites
from tomer_peled_mgi_thesis.training.config import GALILEO_DIR, INPUT_FIELDS, TrainConfig

INPUT_KEYS = ("s_t_x", "sp_x", "t_x", "st_x", "s_t_m", "sp_m", "t_m", "st_m", "months")  # Encoder argument order
SPATIAL_KEYS = ("s_t_x", "s_t_m", "sp_x", "sp_m", "target")  # tensors with (H, W) first, flipped by augmentation
COMPACT = {"s_t_x": torch.float16, "s_t_m": torch.uint8, "sp_m": torch.uint8}  # in-memory storage of large arrays

# Band positions and channel groups come from single_file_galileo, so they cannot drift from the model.
ST_GROUPS = list(sfg.SPACE_TIME_BANDS_GROUPS_IDX)  # S1, S2_RGB, S2_Red_Edge, S2_NIR_10m, S2_NIR_20m, S2_SWIR, NDVI
S1_IDX = [sfg.SPACE_TIME_BANDS.index(b) for b in sfg.S1_BANDS]
S2_IDX = [sfg.SPACE_TIME_BANDS.index(b) for b in sfg.S2_BANDS + ["NDVI"]]
S1_GROUPS = [ST_GROUPS.index("S1")]
S2_GROUPS = [i for i, g in enumerate(ST_GROUPS) if g != "S1"]  # all S2 groups including NDVI
TIME_INPUTS = {  # modality -> (HDF5 dataset, TIME_BANDS positions, time group, value x valid share)
    "ERA5": ("era5", [sfg.TIME_BANDS.index(b) for b in sfg.ERA5_BANDS], "ERA5", False),
    "TC": ("terraclimate", [sfg.TIME_BANDS.index(b) for b in sfg.TC_BANDS], "TC", True),
    "VIIRS": ("viirs", [sfg.TIME_BANDS.index(b) for b in sfg.VIIRS_BANDS], "VIIRS", True),
}


# ---------------- Galileo: src/data/dataset.py ----------------
def galileo_fillna(data: np.ndarray, bands_np: np.ndarray):  # Galileo: src/data/dataset.py Dataset._fillna (verbatim, as a function)
    """Fill NaN/inf with the band mean over the image (and over time), as Galileo does before normalising.

    `data` is `(H, W, [T,] C)`; 1-D/2-D arrays get 0. Returns the input unchanged if nothing is missing.

    Examples:
        >>> x = np.array([[[1.0], [np.nan]], [[3.0], [2.0]]])  # (2, 2, 1)
        >>> float(galileo_fillna(x, np.array(["b"]))[0, 1, 0])
        2.0
    """
    if data.shape[-1] != len(bands_np):
        raise ValueError(f"Expected data to have {len(bands_np)} bands - got {data.shape[-1]}")
    is_nan_inf = np.isnan(data) | np.isinf(data)
    if not is_nan_inf.any():
        return data

    if len(data.shape) <= 2:
        return np.nan_to_num(data, nan=0)
    if len(data.shape) == 3:
        has_time = False
    elif len(data.shape) == 4:
        has_time = True
    else:
        raise ValueError(f"Expected data to be 3D or 4D (x, y, (time), band) - got {data.shape}")

    # treat infinities as NaNs
    data = np.nan_to_num(data, nan=np.nan, posinf=np.nan, neginf=np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean_per_time_band = np.nanmean(data, axis=(0, 1))  # t, b or b

    mean_per_time_band = np.nan_to_num(mean_per_time_band, nan=0, posinf=0, neginf=0)
    assert not (np.isnan(mean_per_time_band).any() | np.isinf(mean_per_time_band).any())

    if is_nan_inf.any():
        if has_time:
            means_to_fill = (
                repeat(
                    np.nanmean(mean_per_time_band, axis=0),
                    "b -> h w t b",
                    h=data.shape[0],
                    w=data.shape[1],
                    t=data.shape[2],
                )
                * is_nan_inf
            )
        else:
            means_to_fill = (
                repeat(mean_per_time_band, "b -> h w b", h=data.shape[0], w=data.shape[1]) * is_nan_inf
            )
        data = np.nan_to_num(data, nan=0, posinf=0, neginf=0) + means_to_fill
    return data


def galileo_ndvi(s2: np.ndarray) -> np.ndarray:  # Galileo: src/data/dataset.py Dataset.calculate_ndi (changed: S2 array with the 10 Galileo S2 bands, NDVI only)
    """NDVI `(B8 - B4) / (B8 + B4)` of an S2 array `(..., 10)`, 0 where the sum is not positive; `(..., 1)`.

    Examples:
        >>> s2 = np.zeros((1, 10)); s2[0, sfg.S2_BANDS.index("B8")] = 3; s2[0, sfg.S2_BANDS.index("B4")] = 1
        >>> galileo_ndvi(s2).tolist()
        [[0.5]]
    """
    band_1_np = s2[..., sfg.S2_BANDS.index("B8")]
    band_2_np = s2[..., sfg.S2_BANDS.index("B4")]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.expand_dims(
            np.where((band_1_np + band_2_np) > 0, (band_1_np - band_2_np) / (band_1_np + band_2_np), 0), -1
        )


def load_normalization_values(path):  # Galileo: src/data/dataset.py Dataset.load_normalization_values (verbatim, as a function)
    """Read Galileo's `normalization.json`; band-count keys become ints, as `Normalizer` expects.

    Examples:
        >>> load_normalization_values(GALILEO_DIR / "config" / "normalization.json")  # doctest: +SKIP
    """
    with path.open("r") as f:
        norm_dict = json.load(f)
    output_dict = {}
    for key, val in norm_dict.items():
        if "n" not in key:
            output_dict[int(key)] = val
        else:
            output_dict[key] = val
    return output_dict


# Galileo: src/data/earthengine/eo.py + src/data/dataset.py shift/div defaults. Only NDVI, location, Dynamic World and
# WorldCereal keep them; all other bands are replaced by the std statistics in Normalizer.
DEFAULT_SHIFT_DIV = {
    len(sfg.SPACE_TIME_BANDS): (np.zeros(13), np.ones(13)),
    len(sfg.SPACE_BANDS): (np.zeros(16), np.array([1.0] * 11 + [100.0] * 5)),
    len(sfg.TIME_BANDS): (np.zeros(6), np.ones(6)),
    len(sfg.STATIC_BANDS): (np.zeros(18), np.array([1.0] * 13 + [100.0] * 5)),
}


class Normalizer:  # Galileo: src/data/dataset.py Normalizer (changed: default shift/div from DEFAULT_SHIFT_DIV)
    """Galileo's normaliser: picks the shift/div of an array by its band count (last axis)."""

    std_bands = {
        len(sfg.SPACE_TIME_BANDS): [b for b in sfg.SPACE_TIME_BANDS if b != "NDVI"],
        len(sfg.SPACE_BANDS): sfg.SRTM_BANDS,
        len(sfg.TIME_BANDS): sfg.TIME_BANDS,
        len(sfg.STATIC_BANDS): sfg.LANDSCAN_BANDS,
    }

    def __init__(self, std: bool = True, normalizing_dicts: dict | None = None, std_multiplier: float = 2):
        self.shift_div_dict = {
            key: {"shift": shift.copy(), "div": div.copy()} for key, (shift, div) in DEFAULT_SHIFT_DIV.items()  # changed: defaults
        }
        self.normalizing_dicts = normalizing_dicts
        if std:
            name_to_bands = {
                len(sfg.SPACE_TIME_BANDS): sfg.SPACE_TIME_BANDS,
                len(sfg.SPACE_BANDS): sfg.SPACE_BANDS,
                len(sfg.TIME_BANDS): sfg.TIME_BANDS,
                len(sfg.STATIC_BANDS): sfg.STATIC_BANDS,
            }
            assert normalizing_dicts is not None
            for key, val in normalizing_dicts.items():
                if isinstance(key, str):
                    continue
                bands_to_replace = self.std_bands[key]
                for band in bands_to_replace:
                    band_idx = name_to_bands[key].index(band)
                    mean = val["mean"][band_idx]
                    std = val["std"][band_idx]
                    min_value = mean - (std_multiplier * std)
                    max_value = mean + (std_multiplier * std)
                    div = max_value - min_value
                    if div == 0:
                        raise ValueError(f"{band} has div value of 0")
                    self.shift_div_dict[key]["shift"][band_idx] = min_value
                    self.shift_div_dict[key]["div"][band_idx] = div

    @staticmethod
    def _normalize(x: np.ndarray, shift_values: np.ndarray, div_values: np.ndarray) -> np.ndarray:
        x = (x - shift_values) / div_values
        return x

    def __call__(self, x: np.ndarray):
        div_values = self.shift_div_dict[x.shape[-1]]["div"]
        return self._normalize(x, self.shift_div_dict[x.shape[-1]]["shift"], div_values)


def load_normalizer(galileo_dir: Path = GALILEO_DIR) -> Normalizer:
    """Galileo's std-mode `Normalizer` with the pretraining statistics in `<galileo_dir>/config/normalization.json`.

    Args:
        galileo_dir: Folder with Galileo's weights and `config/normalization.json` (see its README).

    Returns:
        The normaliser.

    Examples:
        >>> load_normalizer()(np.zeros(len(sfg.TIME_BANDS))).shape  # doctest: +SKIP
        (6,)
    """
    return Normalizer(std=True, normalizing_dicts=load_normalization_values(galileo_dir / "config" / "normalization.json"))


# ---------------- Galileo: src/eval/eval.py ----------------
def dihedral(sample: dict[str, torch.Tensor], k: int) -> dict[str, torch.Tensor]:  # Galileo: src/eval/eval.py DownstreamAugs (changed: one of the same 8 flips/rotations applied to every spatial tensor of a sample, i.e. inputs, masks and target together)
    """Apply flip/rotation `k` (0-7: rotation by `k % 4` x 90 degrees, flipped if `k >= 4`) to a sample.

    Returns a new dict; the input sample is not modified. `k = 0` is the identity.

    Examples:
        >>> s = {k: torch.arange(4.0).reshape(2, 2) for k in SPATIAL_KEYS}
        >>> dihedral(s, 1)["target"].tolist(), s["target"].tolist()
        ([[1.0, 3.0], [0.0, 2.0]], [[0.0, 1.0], [2.0, 3.0]])
    """
    out = dict(sample)
    for key in SPATIAL_KEYS:
        x = torch.rot90(sample[key], k % 4, dims=(0, 1))
        out[key] = x.flip(0) if k >= 4 else x
    return out


# ---------------- this project: Geo-Wiki site files ----------------
@dataclass(frozen=True)
class SiteLayout:
    """Window geometry and time axis of a site file (root and `inputs/` attributes)."""

    window_px: int  # side of the input window, 24
    context_px: int  # unlabelled ring around the labelled block, 7
    galileo_months: np.ndarray  # Galileo month index (0-11) of every 30-day step

    @property
    def label_px(self) -> int:
        """Side of the labelled block in the window centre (10)."""
        return self.window_px - 2 * self.context_px


def read_layout(h5: h5py.File) -> SiteLayout:
    """Read the window geometry and the step months of an open site file.

    Args:
        h5: Site file opened for reading (sections 1 and 2 written).

    Returns:
        The layout.

    Examples:
        >>> with h5py.File(GEOWIKI_H5, "r") as h5:  # doctest: +SKIP
        ...     read_layout(h5).label_px
        10
    """
    return SiteLayout(int(h5.attrs["window_px"]), int(h5.attrs["context_px"]),
                      h5["inputs"].attrs["galileo_months"].astype(np.int64))


def select_sites(path: Path, split: str, dev_subset_only: bool = False, max_sites: int | None = None,
                 seed: int = 42) -> np.ndarray:
    """Rows (positions in the file) of the sites of one split whose inputs are downloaded (`quality/inputs_done`).

    The split is site-level, so no site is in both. `max_sites` draws a seeded random subset, e.g. for quick
    tuning trials or a demonstration.

    Args:
        path: HDF5 site file.
        split: `"train"` or `"val"` (the WorldCover test file has its own split values).
        dev_subset_only: Keep only the 10,000-site development subset (all in the train split).
        max_sites: At most this many sites; None keeps all.
        seed: Seed of the subset draw.

    Returns:
        Ascending row numbers.

    Examples:
        >>> select_sites(GEOWIKI_H5, "val", max_sites=100)  # doctest: +SKIP
    """
    sites = read_sites(path)
    with h5py.File(path, "r") as h5:
        done = h5["quality/inputs_done"][()].astype(bool)
    keep = (sites.split == split).to_numpy() & done
    if dev_subset_only:
        keep &= sites.dev_subset.to_numpy().astype(bool)
    rows = np.flatnonzero(keep)
    if max_sites is not None and max_sites < len(rows):
        rows = np.sort(np.random.default_rng(seed).choice(rows, max_sites, replace=False))
    return rows


def inner_labels(path: Path, rows: np.ndarray) -> np.ndarray:
    """Merged classes (0 = Not sure, 1-7) of the labelled block of each site, `(N, 10, 10)`, in the order of `rows`.

    Args:
        path: HDF5 site file.
        rows: Site rows.

    Returns:
        uint8 label blocks.

    Examples:
        >>> inner_labels(GEOWIKI_H5, np.array([0, 1])).shape  # doctest: +SKIP
        (2, 10, 10)
    """
    rows = np.asarray(rows)
    order = np.argsort(rows)  # h5py needs ascending indices
    with h5py.File(path, "r") as h5:
        c, n = int(h5.attrs["context_px"]), int(h5.attrs["window_px"]) - 2 * int(h5.attrs["context_px"])
        labels = h5["labels/class"][rows[order]][:, c : c + n, c : c + n]
    out = np.empty_like(labels)
    out[order] = labels
    return out


def read_pixel_modality(h5: h5py.File, name: str, row: int, temporal: str, timesteps: int) -> np.ndarray:
    """S1/S2 pixels `(H, W, T or 1, C)` as float32 with NaN for NoData (S2 stores 0 as NoData).

    `temporal="yearly"` reads the stored median of all steps (`inputs/<name>_aggregate`), else the first
    `timesteps` monthly composites.

    Examples:
        >>> read_pixel_modality(h5, "s2", 0, "yearly", 24).shape  # doctest: +SKIP
        (24, 24, 1, 10)
    """
    x = h5[f"inputs/{name}_aggregate"][row] if temporal == "yearly" else h5[f"inputs/{name}"][row][:, :, :timesteps]
    x = x.astype(np.float32)
    if name == "s2":
        x[x == 0] = np.nan
    return x


def site_sample(h5: h5py.File, row: int, cfg: TrainConfig, normalizer: Normalizer, layout: SiteLayout
                ) -> dict[str, np.ndarray]:
    """One site as Galileo inputs (normalised), masks (1 = masked), months and the labelled-block target.

    Only `cfg.modalities`, `cfg.s1_temporal`, `cfg.s2_temporal` and `cfg.timesteps` are used.

    Args:
        h5: Open site file.
        row: Site row.
        cfg: Run config.
        normalizer: Galileo normaliser (`load_normalizer`).
        layout: Window geometry and months (`read_layout`).

    Returns:
        Arrays keyed as `INPUT_KEYS` plus `target` (int64, `(10, 10)`, classes 0-6, -1 = ignored): `s_t_x`
        `(H, W, T, 13)`, `sp_x` `(H, W, 16)`, `t_x` `(T, 6)`, `st_x` `(18,)` and their group masks.

    Examples:
        >>> site_sample(h5, 0, TrainConfig(), load_normalizer(), read_layout(h5))["s_t_x"].shape  # doctest: +SKIP
        (24, 24, 24, 13)
    """
    w, t_len, mods = layout.window_px, cfg.timesteps, set(cfg.modalities)
    s_t_x = np.zeros((w, w, t_len, len(sfg.SPACE_TIME_BANDS)), np.float32)
    s_t_m = np.ones((w, w, t_len, len(ST_GROUPS)), np.float32)
    sp_x = np.zeros((w, w, len(sfg.SPACE_BANDS)), np.float32)
    sp_m = np.ones((w, w, len(sfg.SPACE_BAND_GROUPS_IDX)), np.float32)
    t_x = np.zeros((t_len, len(sfg.TIME_BANDS)), np.float32)
    t_m = np.ones((t_len, len(sfg.TIME_BAND_GROUPS_IDX)), np.float32)
    st_x = np.zeros(len(sfg.STATIC_BANDS), np.float32)
    st_m = np.ones(len(sfg.STATIC_BAND_GROUPS_IDX), np.float32)

    # Space-time: Sentinel-2 (+ NDVI) and Sentinel-1; a yearly composite fills step 0 only.
    if "S2" in mods:
        s2 = galileo_fillna(read_pixel_modality(h5, "s2", row, cfg.s2_temporal, t_len), np.array(sfg.S2_BANDS))
        s2 = np.concatenate([s2, galileo_ndvi(s2)], axis=-1)
        s_t_x[:, :, : s2.shape[2], S2_IDX] = s2
        s_t_m[:, :, : s2.shape[2], S2_GROUPS] = 0
    if "S1" in mods:
        s1 = galileo_fillna(read_pixel_modality(h5, "s1", row, cfg.s1_temporal, t_len), np.array(sfg.S1_BANDS))
        s_t_x[:, :, : s1.shape[2], S1_IDX] = s1
        s_t_m[:, :, : s1.shape[2], S1_GROUPS] = 0

    # Space: SRTM elevation and slope.
    if "SRTM" in mods:
        sp_x[:, :, :2] = galileo_fillna(h5["inputs/srtm"][row].astype(np.float32), np.array(sfg.SRTM_BANDS))
        sp_m[:, :, list(sfg.SPACE_BAND_GROUPS_IDX).index("SRTM")] = 0

    # Time: ERA5 gaps -> band mean over the other steps; TerraClimate / VIIRS -> value x valid share (unmask(0)).
    for key, (name, idx, group, unmask) in TIME_INPUTS.items():
        if key in mods:
            x = h5[f"inputs/{name}"][row][:t_len].astype(np.float32)
            if unmask:
                x = x * h5[f"quality/{name}_valid_frac"][row][:t_len, None].astype(np.float32)
            elif np.isnan(x).any():
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    x = np.where(np.isnan(x), np.nanmean(x, axis=0), x)
            t_x[:, idx] = np.nan_to_num(x, nan=0)
            t_m[:, list(sfg.TIME_BAND_GROUPS_IDX).index(group)] = 0

    # Static: LandScan (value x valid share) and location (stored as unit-sphere x, y, z).
    if "LS" in mods:
        ls = h5["inputs/landscan"][row][0] * h5["quality/landscan_valid_frac"][row]
        st_x[sfg.STATIC_BANDS.index("b1")] = np.nan_to_num(ls, nan=0)
        st_m[list(sfg.STATIC_BAND_GROUPS_IDX).index("LS")] = 0
    if "location" in mods:
        st_x[[sfg.STATIC_BANDS.index(b) for b in sfg.LOCATION_BANDS]] = h5["inputs/location"][row]
        st_m[list(sfg.STATIC_BAND_GROUPS_IDX).index("location")] = 0

    # Target: the labelled inner block only; classes 1-7 -> 0-6, 0 ("Not sure") -> -1 (ignored).
    c, n = layout.context_px, layout.label_px
    target = h5["labels/class"][row][c : c + n, c : c + n].astype(np.int64) - 1

    return {
        "s_t_x": normalizer(s_t_x).astype(np.float32), "sp_x": normalizer(sp_x).astype(np.float32),
        "t_x": normalizer(t_x).astype(np.float32), "st_x": normalizer(st_x).astype(np.float32),
        "s_t_m": s_t_m, "sp_m": sp_m, "t_m": t_m, "st_m": st_m,
        "months": layout.galileo_months[:t_len].copy(), "target": target,
    }


class GeowikiGalileoDataset(Dataset):
    """Sites of an HDF5 site file as Galileo samples (a PyTorch map-style dataset).

    With `preload=True` every sample is built once and kept in memory, compactly (space-time inputs as float16,
    masks as uint8: about 0.45 MB per site with all 24 steps), and converted back to float32 per item. Without
    preloading, each item is read from the file; the file is opened lazily in each loader worker. With
    `augment=True` every item gets one of Galileo's 8 flips/rotations, drawn from torch's global generator (seed it
    per epoch for reproducible order; with loader workers each worker has its own seeded generator).

    Args:
        path: HDF5 site file (the Geo-Wiki file or the WorldCover test file, same layout).
        rows: Site rows (`select_sites`).
        cfg: Run config; only its input settings (`INPUT_FIELDS`) are used.
        augment: Random flips/rotations (training only).
        preload: Build all samples up front.
        galileo_dir: Folder with Galileo's `config/normalization.json`.

    Examples:
        >>> ds = GeowikiGalileoDataset(GEOWIKI_H5, select_sites(GEOWIKI_H5, "val", max_sites=2), TrainConfig())  # doctest: +SKIP
        >>> ds[0]["target"].shape  # doctest: +SKIP
        torch.Size([10, 10])
    """

    def __init__(self, path: Path, rows: np.ndarray, cfg: TrainConfig, augment: bool = False, preload: bool = True,
                 galileo_dir: Path = GALILEO_DIR):
        self.path, self.rows, self.cfg, self.augment = Path(path), np.asarray(rows), cfg, augment
        self.normalizer = load_normalizer(galileo_dir)
        with h5py.File(self.path, "r") as h5:
            self.layout = read_layout(h5)
            self.cache = [self._load(h5, r) for r in self.rows] if preload else None
        self._h5 = None  # opened on first use in each worker when not preloaded

    def _load(self, h5: h5py.File, row: int) -> dict[str, torch.Tensor]:
        sample = {k: torch.from_numpy(v) for k, v in site_sample(h5, int(row), self.cfg, self.normalizer, self.layout).items()}
        return {k: v.to(COMPACT[k]) if k in COMPACT else v for k, v in sample.items()}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        if self.cache is not None:
            sample = self.cache[i]
        else:
            if self._h5 is None:
                self._h5 = h5py.File(self.path, "r")
            sample = self._load(self._h5, self.rows[i])
        sample = {k: v.float() if k in COMPACT else v for k, v in sample.items()}
        return dihedral(sample, int(torch.randint(8, (1,)))) if self.augment else sample

    def __getstate__(self) -> dict:  # an open h5py file cannot be sent to loader workers
        return {**self.__dict__, "_h5": None}

    def inner_labels(self) -> np.ndarray:
        """Merged classes (0 = Not sure, 1-7) of the labelled block of every site, `(N, 10, 10)`, in row order."""
        return inner_labels(self.path, self.rows)

    def input_settings(self) -> dict:
        """The config values the samples were built with (`INPUT_FIELDS`)."""
        return {k: getattr(self.cfg, k) for k in INPUT_FIELDS}


def make_datasets(cfg: TrainConfig, path: Path, train_rows: np.ndarray, val_rows: np.ndarray, preload: bool = True,
                  galileo_dir: Path = GALILEO_DIR) -> tuple[GeowikiGalileoDataset, GeowikiGalileoDataset]:
    """Training (augmented as `cfg.augment`) and validation datasets of one run, as `finetune.train_model` expects.

    Args:
        cfg: Run config.
        path: HDF5 site file.
        train_rows, val_rows: Site rows (`select_sites`).
        preload: Keep all samples in memory (about 0.45 MB per site with all 24 steps).
        galileo_dir: Folder with Galileo's `config/normalization.json`.

    Returns:
        `(train_data, val_data)`.

    Examples:
        >>> train_data, val_data = make_datasets(TrainConfig(), GEOWIKI_H5, train_rows, val_rows)  # doctest: +SKIP
    """
    return (GeowikiGalileoDataset(path, train_rows, cfg, augment=cfg.augment, preload=preload, galileo_dir=galileo_dir),
            GeowikiGalileoDataset(path, val_rows, cfg, augment=False, preload=preload, galileo_dir=galileo_dir))
