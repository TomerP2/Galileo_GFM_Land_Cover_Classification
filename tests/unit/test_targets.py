"""Regression tests for the reference-site preparation (section 1).

Protects two consequential behaviours: labels must land on the right window pixels (a
shifted raster would misalign every label with the inputs), and the development subset must
contain exactly the requested sites and meet each class minimum.
"""

import numpy as np
import pandas as pd
import pytest
from pyproj import Transformer

from tomer_peled_mgi_thesis.classes import CLASS_NAMES, class_lookup
from tomer_peled_mgi_thesis.targets.grid import site_grid
from tomer_peled_mgi_thesis.targets.sampling import split_and_subsample


def test_site_grid_places_labels_on_window_pixels() -> None:
    """A 10 x 10 site on the UTM 10 m grid fills pixels 7..16 in row-major cell order."""
    # Arrange: cell centres on zone 33S, row-major from the top-left, class = cell index + 1.
    east, north = np.meshgrid(712_345 + 10 * np.arange(10), 9_100_005 - 10 * np.arange(10))
    lon, lat = Transformer.from_crs(32733, 4326, always_xy=True).transform(east.ravel(), north.ravel())
    cells = pd.DataFrame({"center_x": lon, "center_y": lat, "class_id": np.arange(1, 101)})

    # Act
    grid = site_grid(cells)

    # Assert
    assert grid["epsg"] == 32733
    assert grid["grid_residual_m"] == pytest.approx(0, abs=1e-3)
    assert (grid["labels"][7:17, 7:17] == np.arange(1, 101).reshape(10, 10)).all()
    assert grid["labels"].sum() == np.arange(1, 101).sum()  # context margin stays 0


def test_class_lookup_rejects_unmapped_class() -> None:
    """A new source class must not silently become unlabelled."""
    labels = pd.DataFrame({"class_id": [1], "class_name": ["mangrove"]})
    with pytest.raises(ValueError, match="mangrove"):
        class_lookup(labels)


def test_dev_subset_has_requested_size_and_class_minimums() -> None:
    """The draw returns exactly n sites, only from the training pool, meeting every minimum."""
    # Arrange: 2,000 synthetic sites dominated by one class; Water and Built-up are rare.
    rng = np.random.default_rng(0)
    n = 2_000
    shares = rng.dirichlet([0.1, 0.15, 0.3, 0.2, 0.22, 0.01, 0.02], size=n)  # mostly single-class sites
    counts = np.stack([rng.multinomial(100, p) for p in shares])
    merged = pd.DataFrame(counts, columns=CLASS_NAMES).assign(
        sampleid=np.arange(n), longitude=rng.uniform(-15, 45, n), latitude=rng.uniform(-30, 30, n), unlabelled=0,
    )

    # Act
    table = split_and_subsample(merged, n_sites=200, min_pixels=1_000)

    # Assert
    dev = table[table.dev_subset]
    assert len(dev) == 200
    assert set(dev.split) == {"train_pool"}
    pool = table[table.split == "train_pool"]
    required = np.minimum(1_000, pool[CLASS_NAMES].sum())
    assert (dev[CLASS_NAMES].sum() >= required).all()
