# zarrscape

**Stream gridded data onto 3D terrain**: elevation, snow depth, radar, model output, land cover, satellite images.
zarrscape builds a tiled [Zarr v3](https://zarr.dev) store from your files, and its browser viewer fetches only the
tiles in view, so even a very large site opens quickly and zooms down to its finest cells. It runs in an app window
on your computer, in a Jupyter notebook, or from any static web host.

<figure markdown="span">
  ![Banner Summit, Idaho: airborne LiDAR snow depth on 15 March 2021, draped on the 3 m LiDAR terrain.](images/home.png)
  <figcaption>Banner Summit, Idaho: airborne LiDAR snow depth on 15 March 2021, draped on the 3 m LiDAR terrain.</figcaption>
</figure>

```python
import zarrscape as zs

store = zs.Store.create("site.zarr", "dem.tif", title="My site")  # the base map: the 3D terrain
store.add_layer("snow_depth", "snow_depth.tif", units="m")  # any file GDAL reads, mapped onto the base
zs.view(store)  # opens in an app window
```

## What it does

- **Build** a store from GeoTIFF, COG, NetCDF or any file GDAL reads, an xarray `DataArray`, a Zarr array or a NumPy
  array. Every layer lands on one base grid, as a pyramid of levels. Builds run in parallel, in bounded memory
  whatever the size, and resume where they stopped.
- **View** it in 3D. The base is the terrain and any layer is draped on it; up to four linked maps share one
  camera; tap a cell for its exact value, latitude and longitude.
- **Publish** it (experimental) as a folder of plain files for GitHub Pages, S3 or any web server: no server code, no
  tile server.

zarrscape is an early release: the store format and publishing may still change in 0.2, and a store then has to be
built again from its sources, so keep them.

## Where to go next

- [Getting started](getting-started.md): install, the demo, your first store.
- The guides: [building a store](guide/building.md), [layers](guide/layers.md), [viewing](guide/viewing.md),
  [publishing](guide/publishing.md), [large stores](guide/large-stores.md), the [command line](guide/command-line.md).
- [The store format](format.md), for reading a store without zarrscape.
- The [API reference](reference/store.md).
