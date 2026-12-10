# Natural Earth country boundaries

Source: [Natural Earth 1:110m Admin 0 countries](https://www.naturalearthdata.com/downloads/110m-cultural-vectors/110m-admin-0-countries/),
mirrored unchanged at
`https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_admin_0_countries.geojson`.
License: [public domain](https://www.naturalearthdata.com/about/terms-of-use/).

The download notebook pins the exact content to SHA256
`6866c877d39cba9c357620878839b336d569f8c662d3cfab4cb1dbe2d39c977f`,
matching the boundary used by the supplied Geo-Wiki notebook. The original release
number of that legacy GeoJSON is not established; this identifies its bytes rather
than claiming a release version. A changed upstream file requires a deliberate
boundary review, not an automatic checksum update.

Retrieve `countries.geojson` with `pixi run --locked check-target-data`.
The file contains WGS84 geometries and country attributes. Exploration selects
`CONTINENT = Africa` and includes sites whose mean annotation centre is covered
by the combined polygon, including its boundary. This coarse geography may omit
small islands and coastal detail; it is not a 2015 political boundary reconstruction.

Keep the original file unchanged. The executed notebook records whether it was
downloaded or reused; SHA256 identifies the source for reproduction. Generated
coverage maps live under `runs/figures/geowiki/14871660/`.

This checkout acquired and verified the mirrored GeoJSON on 2026-10-14 through
the executed download notebook.
