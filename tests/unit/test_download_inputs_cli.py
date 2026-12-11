"""Site groups of the `download-inputs` command.

A wrong group would spend Earth Engine budget on the wrong sites (e.g. validation sites during the
dev run), so each group must pick exactly its sites. No Earth Engine access.
"""

import pandas as pd
import pytest

from tomer_peled_mgi_thesis.inputs.__main__ import select_site_ids


@pytest.mark.parametrize(("group", "expected"), [
    ("dev", [1, 3]),
    ("train", [1, 2, 3]),
    ("val", [4, 5]),
    ("all", [1, 2, 3, 4, 5]),
])
def test_site_groups_select_their_sites(group: str, expected: list[int]) -> None:
    # Arrange: dev_subset stored as uint8, as h5py may return it.
    sites = pd.DataFrame({"site_id": [1, 2, 3, 4, 5], "split": ["train", "train", "train", "val", "val"],
                          "dev_subset": pd.Series([1, 0, 1, 0, 0], dtype="uint8")})

    # Act / Assert
    assert select_site_ids(sites, group).tolist() == expected


def test_unknown_site_group_is_rejected() -> None:
    sites = pd.DataFrame({"site_id": [1], "split": ["train"], "dev_subset": [True]})
    with pytest.raises(ValueError, match="Unknown site group"):
        select_site_ids(sites, "test")
