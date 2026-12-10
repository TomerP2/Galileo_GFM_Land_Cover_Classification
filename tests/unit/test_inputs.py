"""Regression test for appending inputs to the HDF5 site file (section 2).

Protects the consequential behaviour of the resumable batch writes: each staged stack must land
in its own site's row (a misaligned write would silently pair inputs with another site's labels),
finished sites must be marked done and skipped on the next call, and unwritten rows stay NoData.
No Earth Engine access: stacks are synthetic.
"""

from datetime import date

import h5py
import numpy as np
import pandas as pd

from tomer_peled_mgi_thesis.h5store import create_site_file
from tomer_peled_mgi_thesis.inputs.build import DONE, pending_sites, prepare_site_file, write_staged_sites
from tomer_peled_mgi_thesis.inputs.download import prepare_staging_dir, staged_path
from tomer_peled_mgi_thesis.inputs.stack import StackSpec


def test_staged_sites_are_written_to_their_rows_and_skipped_afterwards(tmp_path) -> None:
    # Arrange: 4 sites (2 in the dev subset), a 2-step 4 x 4 px stack, every band of a site = its ID.
    spec = StackSpec(start_date=date(2016, 1, 1), end_date=date(2016, 3, 1), days_per_step=30, window_px=4)
    sites = pd.DataFrame({"site_id": [10, 20, 30, 40], "dev_subset": [False, True, False, True],
                          "lat": [0.0, 1.0, 2.0, 3.0], "lon": [0.0] * 4})
    h5_path = create_site_file(tmp_path / "sites.h5", sites, {})
    staging = prepare_staging_dir(tmp_path / "npy", spec)
    prepare_site_file(h5_path, spec, landscan_ids=[])
    for site_id in (40, 20):
        np.save(staged_path(staging, site_id), np.full((len(spec.band_names), 4, 4), site_id, np.float32))

    # Act: the dev sites come first; write them in a batch.
    pending = pending_sites(h5_path)
    write_staged_sites(h5_path, pending[pending.dev_subset], staging, spec)

    # Assert
    assert pending.site_id.tolist() == [20, 40, 10, 30]
    with h5py.File(h5_path) as h5:
        elevation = h5["inputs/srtm"][:, 0, 0, 0]
        assert np.array_equal(elevation, [np.nan, 20, np.nan, 40], equal_nan=True)
        assert h5["inputs/era5"][3].tolist() == [[40, 40], [40, 40]]
        assert h5[DONE][()].tolist() == [False, True, False, True]
    assert pending_sites(h5_path).site_id.tolist() == [10, 30]
    assert not any(staging.glob("*0.npy"))  # written stacks are removed from staging
