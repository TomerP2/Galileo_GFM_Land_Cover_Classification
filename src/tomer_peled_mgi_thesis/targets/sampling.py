"""Site selection for the reference data: Africa, validation split and the development subset.

The development subset follows Zhu et al. (2016): proportional allocation of pixels per
class, with classes below a minimum raised to that minimum. Because pixels come in sites
of 100 mixed cells, sites (not pixels) are drawn, each with a calibrated inclusion
probability, using a systematic probability-proportional-to-size draw along a serpentine
geographic path (notebook 0.10).
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.optimize import brentq
from sklearn.model_selection import train_test_split

from tomer_peled_mgi_thesis.classes import CLASS_NAMES


def select_africa(sites: pd.DataFrame, boundary_path: Path) -> pd.Series:
    """Flag sites whose mean centre lies inside or on Africa's boundary.

    Africa is the union of Natural Earth countries with `CONTINENT == "Africa"`. The coarse
    1:110m boundary can miss small islands and coastal sites.

    Args:
        sites: One row per site with `longitude` and `latitude` (WGS84 degrees).
        boundary_path: Natural Earth countries file with a `CONTINENT` column and a CRS.

    Returns:
        Boolean series with the index of `sites`, True for African sites.

    Raises:
        ValueError: If the boundary file has no CRS.

    Examples:
        >>> in_africa = select_africa(sites, BOUNDARY_PATH)  # doctest: +SKIP
        >>> int(in_africa.sum())  # doctest: +SKIP
        44644
    """
    countries = gpd.read_file(boundary_path)
    if countries.crs is None:
        raise ValueError("Boundary CRS is missing; do not infer it from coordinate ranges")
    africa = countries.to_crs("EPSG:4326").loc[lambda c: c.CONTINENT.eq("Africa")].geometry.union_all()
    shapely.prepare(africa)
    centres = shapely.points(sites.longitude.to_numpy(), sites.latitude.to_numpy())
    return pd.Series(shapely.covers(africa, centres), index=sites.index, name="in_africa")


def labelled_sites(merged: pd.DataFrame) -> pd.DataFrame:
    """Drop sites without any labelled cell and add each site's dominant class.

    Args:
        merged: Merged class counts per site (`classes.merge_class_counts`).

    Returns:
        A new frame of sites with at least one labelled cell (index reset), plus
        `dominant_class`: the merged class name with most pixels (first in `CLASS_NAMES` on ties).

    Examples:
        >>> frame = pd.DataFrame({"sampleid": [1, 2], "unlabelled": [100, 10],
        ...                       **{c: [0, 0] for c in CLASS_NAMES}}).assign(Trees=[0, 90])
        >>> labelled_sites(frame)[["sampleid", "dominant_class"]].values.tolist()
        [[2, 'Trees']]
    """
    sites = merged[merged[CLASS_NAMES].sum(axis=1) > 0].reset_index(drop=True)
    return sites.assign(dominant_class=sites[CLASS_NAMES].idxmax(axis=1))


def split_validation(
    sites: pd.DataFrame, fraction: float = 0.2, seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split sites into a training pool and a validation set, stratified by dominant class.

    The split is random at site level (not spatially blocked), so no site is split, but
    neighbouring sites can fall on both sides.

    Args:
        sites: Sites with a `dominant_class` column (`labelled_sites`).
        fraction: Share of sites in the validation set.
        seed: Random seed of the split.

    Returns:
        `(train_pool, validation)`, each in the original row order of `sites`.

    Examples:
        >>> frame = pd.DataFrame({"sampleid": range(10), "dominant_class": ["Trees"] * 5 + ["Water"] * 5})
        >>> pool, val = split_validation(frame)
        >>> len(pool), len(val), sorted(val.dominant_class)
        (8, 2, ['Trees', 'Water'])
    """
    train_pool, validation = train_test_split(
        sites, test_size=fraction, stratify=sites.dominant_class, random_state=seed,
    )
    return train_pool.sort_index(), validation.sort_index()


def class_targets(train_pool: pd.DataFrame, n_sites: int, min_pixels: int) -> pd.DataFrame:
    """Labelled-pixel targets per class for a subset of `n_sites` sites (Zhu et al., 2016).

    Start from proportional allocation of the labelled pixels expected in `n_sites` sites,
    raise classes below `min_pixels` to the minimum (or to all pixels available in the pool,
    "take all") and shrink the other classes proportionally so that the total stays fixed.

    Args:
        train_pool: Pool sites with one pixel count column per merged class and `unlabelled`.
        n_sites: Number of sites in the subset.
        min_pixels: Minimum labelled pixels per class.

    Returns:
        One row per class (`CLASS_NAMES` order) with `available` (pixels in the pool),
        `proportional`, `target` (float pixels), `raised_to_minimum` and `take_all` (bool).

    Examples:
        >>> pool = pd.DataFrame({**{c: [0] for c in CLASS_NAMES}, "unlabelled": [0]})
        >>> pool = pd.concat([pool.assign(Trees=90, Water=10)] * 100, ignore_index=True)
        >>> class_targets(pool, n_sites=10, min_pixels=200).loc[["Trees", "Water"], "target"].tolist()
        [800.0, 200.0]
    """
    available = train_pool[CLASS_NAMES].sum()
    site_pixels = train_pool[CLASS_NAMES + ["unlabelled"]].sum(axis=1).mean()
    labelled_total = n_sites * site_pixels * available.sum() / (available.sum() + train_pool.unlabelled.sum())
    proportional = labelled_total * available / available.sum()

    target = proportional.copy()
    raised = pd.Series(False, index=CLASS_NAMES)
    while (target[~raised] < min_pixels).any():  # raising one class lowers the others; repeat until stable
        raised |= target < min_pixels
        target[raised] = np.minimum(min_pixels, available[raised])
        target[~raised] = proportional[~raised] * (labelled_total - target[raised].sum()) / proportional[~raised].sum()
    return pd.DataFrame({
        "available": available, "proportional": proportional, "target": target,
        "raised_to_minimum": raised, "take_all": target >= available,
    })


def inclusion_probabilities(
    train_pool: pd.DataFrame, n_sites: int, targets: pd.DataFrame,
    calibration_margin: float = 1.03, max_iterations: int = 200,
) -> np.ndarray:
    """Calibrated inclusion probability of every pool site, summing to `n_sites`.

    Sites containing a take-all class get probability 1. For the other sites,
    `pi = min(1, k * sum_c r_c * n_sc)` with `n_sc` the site's pixels of class `c`; `k` makes
    the probabilities sum to the sites still to draw, and the class weights `r_c` are adjusted
    until the expected class shares of the subset match the targets. Raised classes aim
    `calibration_margin` above their minimum, so a random draw usually clears it.

    Args:
        train_pool: Pool sites with one pixel count column per merged class.
        n_sites: Number of sites in the subset.
        targets: Output of `class_targets`.
        calibration_margin: Factor on the target of classes raised to the minimum.
        max_iterations: Calibration iteration limit.

    Returns:
        Float array with one probability per pool row, in `train_pool` order.

    Raises:
        RuntimeError: If the calibration does not converge.

    Examples:
        >>> probs = inclusion_probabilities(pool, 10_000, class_targets(pool, 10_000, 40_000))  # doctest: +SKIP
        >>> round(probs.sum())  # doctest: +SKIP
        10000
    """
    target, raised, take_all = targets.target, targets.raised_to_minimum, targets.take_all
    pixels = train_pool[CLASS_NAMES].to_numpy(float)
    forced = (pixels[:, take_all.to_numpy()] > 0).any(axis=1)
    free_pixels, free_sites = pixels[~forced], n_sites - forced.sum()

    # Goal shares: raised classes get the margin, the others shrink to keep the total.
    margin = raised & ~take_all
    goal = target.where(~margin, target * calibration_margin)
    goal[~raised] *= (target.sum() - goal[raised].sum()) / target[~raised].sum()
    goal_share = (goal / goal.sum()).to_numpy()
    free = ~take_all.to_numpy()  # take-all classes are covered by the forced sites

    def free_probabilities(rates: np.ndarray) -> np.ndarray:
        weight = free_pixels @ rates
        k = brentq(lambda k: np.minimum(1, k * weight).sum() - free_sites, 0, 10 * free_sites / weight.sum())
        return np.minimum(1, k * weight)

    rates = np.where(free, 1 / targets.available.to_numpy(), 0.0)
    for _ in range(max_iterations):
        expected = pixels[forced].sum(axis=0) + free_probabilities(rates) @ free_pixels
        update = goal_share[free] / (expected[free] / expected.sum())
        rates[free] *= update
        if np.abs(update - 1).max() < 1e-4:
            break
    else:
        raise RuntimeError("Calibration did not converge; check the targets")

    probabilities = np.ones(len(train_pool))
    probabilities[~forced] = free_probabilities(rates)
    return probabilities


def draw_sites(
    train_pool: pd.DataFrame, probabilities: np.ndarray, n_sites: int, min_pixels: int,
    seed: int = 42, max_draws: int = 50, lat_band_deg: float = 1.0,
) -> tuple[np.ndarray, int]:
    """Systematic PPS draw of exactly `n_sites` pool sites that meets every class minimum.

    Sites are ordered along a serpentine path through latitude bands (west to east, then
    east to west in the next band), probabilities are accumulated along the path, and one
    site is taken at each unit step from a random start. Draw `i` uses seed `seed + i`; a
    draw is accepted if every class reaches `min(min_pixels, available)`.

    Args:
        train_pool: Pool sites with `longitude`, `latitude` and one pixel count column per class.
        probabilities: Inclusion probabilities (`inclusion_probabilities`), summing to `n_sites`.
        n_sites: Number of sites to draw.
        min_pixels: Minimum labelled pixels per class.
        seed: Seed of the first draw.
        max_draws: Redraw limit.
        lat_band_deg: Height of the latitude bands of the serpentine path (degrees).

    Returns:
        `(chosen, draw)`: boolean array over `train_pool` rows marking the drawn sites, and the
        index of the accepted draw.

    Raises:
        RuntimeError: If no draw meets every minimum within `max_draws`.

    Examples:
        >>> chosen, draw = draw_sites(pool, probs, 10_000, 40_000)  # doctest: +SKIP
        >>> int(chosen.sum())  # doctest: +SKIP
        10000
    """
    pixels = train_pool[CLASS_NAMES].to_numpy(float)
    band = np.floor(train_pool.latitude.to_numpy() / lat_band_deg)
    along_band = np.where(band % 2 == 0, train_pool.longitude, -train_pool.longitude)
    path = np.lexsort((along_band, band))
    cumulative = np.cumsum(probabilities[path])
    required = np.minimum(min_pixels, pixels.sum(axis=0))

    for draw in range(max_draws):
        start = np.random.default_rng(seed + draw).uniform()
        picked = path[np.searchsorted(cumulative, start + np.arange(n_sites))]
        if len(np.unique(picked)) == n_sites and (pixels[picked].sum(axis=0) >= required).all():
            chosen = np.zeros(len(train_pool), bool)
            chosen[picked] = True
            return chosen, draw
    raise RuntimeError(f"No draw met every minimum in {max_draws} draws; raise the calibration margin")


def split_and_subsample(
    merged: pd.DataFrame, validation_fraction: float = 0.2, n_sites: int = 10_000, min_pixels: int = 40_000,
    calibration_margin: float = 1.03, seed: int = 42, max_draws: int = 50, lat_band_deg: float = 1.0,
) -> pd.DataFrame:
    """Assign every site to a split and draw the development subset from the training pool.

    Runs `labelled_sites`, `split_validation`, `class_targets`, `inclusion_probabilities` and
    `draw_sites` with the settings of notebook 0.10.

    Args:
        merged: Merged class counts of the candidate (e.g. African) sites.
        validation_fraction: Share of labelled sites in the validation split.
        n_sites: Size of the development subset (sites).
        min_pixels: Minimum labelled pixels per class in the subset.
        calibration_margin: See `inclusion_probabilities`.
        seed: Seed of the validation split and the first subset draw.
        max_draws: See `draw_sites`.
        lat_band_deg: See `draw_sites`.

    Returns:
        `merged` (same rows and order) plus `dominant_class`, `split` (`train_pool`,
        `validation`, or `excluded` for sites without a labelled cell), `dev_subset` (bool) and
        `inclusion_prob` (pool sites only, else NaN). Same table as `africa_sites_split.csv`.

    Examples:
        >>> table = split_and_subsample(merged_africa)  # doctest: +SKIP
        >>> int(table.dev_subset.sum())  # doctest: +SKIP
        10000
    """
    sites = labelled_sites(merged)
    train_pool, validation = split_validation(sites, validation_fraction, seed)
    targets = class_targets(train_pool, n_sites, min_pixels)
    probabilities = inclusion_probabilities(train_pool, n_sites, targets, calibration_margin)
    chosen, _ = draw_sites(train_pool, probabilities, n_sites, min_pixels, seed, max_draws, lat_band_deg)
    return assign_splits(merged, train_pool, validation, chosen, probabilities)


def assign_splits(
    merged: pd.DataFrame, train_pool: pd.DataFrame, validation: pd.DataFrame,
    chosen: np.ndarray, probabilities: np.ndarray,
) -> pd.DataFrame:
    """Combine the split, the drawn subset and the inclusion probabilities into one site table.

    Args:
        merged: Merged class counts of all candidate sites.
        train_pool: Training-pool sites with `sampleid` and `dominant_class` (`split_validation`).
        validation: Validation sites with `sampleid` and `dominant_class`.
        chosen: Boolean array over `train_pool` rows marking the subset (`draw_sites`).
        probabilities: Inclusion probabilities over `train_pool` rows.

    Returns:
        `merged` (same rows and order) plus `dominant_class`, `split` (`train_pool`,
        `validation` or `excluded`), `dev_subset` (bool) and `inclusion_prob` (NaN outside the pool).

    Examples:
        >>> merged = pd.DataFrame({"sampleid": [1, 2, 3]})
        >>> pool = pd.DataFrame({"sampleid": [1], "dominant_class": ["Trees"]})
        >>> val = pd.DataFrame({"sampleid": [2], "dominant_class": ["Water"]})
        >>> assign_splits(merged, pool, val, np.array([True]), np.array([0.5])).split.tolist()
        ['train_pool', 'validation', 'excluded']
    """
    assignments = pd.concat([
        train_pool[["sampleid", "dominant_class"]].assign(dev_subset=chosen, inclusion_prob=probabilities,
                                                          split="train_pool"),
        validation[["sampleid", "dominant_class"]].assign(split="validation", dev_subset=False),
    ])
    table = merged.merge(assignments, on="sampleid", how="left")
    table["split"] = table.split.fillna("excluded")
    table["dev_subset"] = table.dev_subset.eq(True)
    return table
