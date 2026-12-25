# Changelog

All notable changes to zarrscape. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-12-24

An early release: the store format may still change in 0.2, and stores then have to be built again from their sources.

### Added

- **Stores.** `zs.Store.create` builds a store's base map from any file GDAL reads, an xarray `DataArray`, a Zarr
  array or a NumPy array with its `zs.Grid`, in a projected CRS (local UTM by default for maps in degrees or feet),
  at its own or a chosen resolution. `add_layer` maps any source onto the base grid: layer kinds terrain,
  continuous, difference, coherence, fraction, phase, categorical and bands (several bands, with true-colour and
  index views); dates; their own cell size; explicit pyramid levels; colour scales, ranges and classes; a
  full-precision copy beside the int16 tiles. Builds run in parallel, in bounded memory whatever the size, and resume
  where they stopped. `rebuild_layer` and `rebuild` remake layers from their saved recipes; `read`, `validate`,
  `describe`, `set_ground` and `remove_layer`.
- **The store format** (version 0.1): Zarr v3 with sharding, readable by zarr-python and xarray (one-band layers
  decoded, no data as NaN), plus `zarrscape.json` for the viewer. See
  [docs/format.md](https://github.com/AnantGahlaut/zarrscape/blob/main/docs/format.md).
- **The viewer**, in WebGL 2: the terrain in 3D with any layer draped on it, streamed tile by tile at the detail the
  view needs, from a site's whole extent down to 1 cm cells. Up to four linked maps on one camera; a layer menu per
  map; colour bars, the resolution shown, a scale bar and a north arrow; tapping a cell gives its exact value,
  latitude and longitude, pinned to its place. Shadings soft, strong, flat and sun.
- `zs.view` shows a store (local folder or URL) in an app window, a browser tab or a Jupyter notebook, with what is
  shown chosen in code; `zs.serve` runs the local server alone.
- `zs.publish` (experimental: its options and the folder's layout may change in 0.2) writes a folder that any static
  host serves (GitHub Pages, S3, a plain web server), with the store copied or linked by URL.
- The `zarrscape` command: `view`, `publish`, `demo`, `describe`, `validate`.
- `zarrscape.examples`: a synthetic site (no download) and Banner Summit, Idaho, from public LiDAR and satellite
  images.
- A documentation site: getting started, guides to building, layers, viewing, publishing, large stores and the
  command line, the store format, and an API reference; every example in it runs as a test.
