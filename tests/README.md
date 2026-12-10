# Tests

Use `unit/` for small behavior/regression tests, `integration/` for connected stages
when needed, and `fixtures/` for tiny non-sensitive test inputs. The unit tests cover
safe run logging, label placement and the dev-subset draw (section 1), and that input
batches are written to the right HDF5 rows and skipped on resume (section 2). None of
them use the network or Earth Engine.

Run `pixi run test`. Read [the testing guide](../guides/testing.md) before adding tests.
