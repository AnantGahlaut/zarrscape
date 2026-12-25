# zarrscape

Stream gridded data (terrain, snow depth, radar, model output, land cover, satellite images) onto 3D terrain, in an
app window on your computer or on any static web host. zarrscape builds a tiled
[Zarr v3](https://zarr.dev) store from your files, and its browser viewer fetches only the tiles in view, so even a
very large site opens quickly and zooms down to its finest cells.

![Banner Summit, Idaho: airborne LiDAR snow depth on 15 March 2021, draped on the 3 m LiDAR terrain.](https://raw.githubusercontent.com/AnantGahlaut/zarrscape/main/docs/images/home.png)

- **Build** a store from GeoTIFF, COG, NetCDF or any file GDAL reads, an xarray `DataArray`, a Zarr array or a NumPy
  array. Every layer is mapped onto one base grid and stored as a pyramid of levels; builds run in parallel, in
  bounded memory, and resume where they stopped.
- **View** it in 3D: the base is the terrain, any layer is draped on it. Up to four linked maps share one camera.
  Tap a cell for its exact value, latitude and longitude.
- **Publish** it (experimental) as a folder of plain files for GitHub Pages, S3 or any web server. No server code, no
  tile server.

**This is an early release.** The store format and `zs.publish` may still change in 0.2, and a store then has to be
built again from its sources, so keep them.

## Install

```
pip install zarrscape
```

Python 3.12 or newer. The viewer runs in any browser with WebGL 2; with Chrome or Edge installed it opens as an
app window.

## Try it

```
zarrscape demo
```

builds a made-up mountain with snow, a model, its error, land cover and a satellite image (nothing to download), and
opens it.

## Use it

```python
import zarrscape as zs

store = zs.Store.create("site.zarr", "dem.tif", title="My site")  # the base map: the 3D terrain
store.add_layer("snow_depth", "snow_depth.tif", units="m")  # any file GDAL reads, mapped onto the base
store.add_layer("model", "model.tif", units="m")
error = store.read("model") - store.read("snow_depth")  # NumPy arrays on the base grid
store.add_layer("error", error, kind="difference", label="Model minus LiDAR")

zs.view(store, layers=["snow_depth", "error"])  # two linked maps in an app window
zs.publish(store, "site_web")  # the viewer and the store as plain files, ready to upload
```

Layers can have dates (`date="2021-03-15"`; the viewer then offers each date), several bands (`kind="bands"`, shown
as true colour or an index), classes (`kind="categorical"`), their own cell size, colour scale and range. What the
viewer shows first is set in code: `zs.view(store, layer="snow_depth", shading="sun", sun=(225, 30))`.

`zs.view` also takes a store's URL, and `zs.publish(store, folder, store_url=...)` links to a store hosted elsewhere
(e.g. S3) instead of copying it.

## In the viewer

| | |
| --- | --- |
| Drag | turn around the middle of the map |
| Right-drag, Shift + drag, two fingers | move |
| Wheel, pinch | zoom towards the cursor |
| Tap | the cell's value, latitude and longitude (Esc hides it) |
| A map's layer name, or L | choose its layer; add a linked map, or close one |
| R | back to the whole site |
| + / - | stretch the heights more or less |
| F | full screen |

## Command line

| Command | Does |
| --- | --- |
| `zarrscape view STORE` | show a store (options as `zs.view`: `--layer`, `--shading`, `--sun`, ...) |
| `zarrscape publish STORE FOLDER` | write a folder any static host serves |
| `zarrscape demo` | build the synthetic example site and show it |
| `zarrscape describe STORE` | print its grid and layers |
| `zarrscape validate STORE` | check it (exit code 1 when it has problems) |

## The store

A store is a folder in standard Zarr v3 with sharding: zarr-python and xarray open it directly, and
[docs/format.md](https://github.com/AnantGahlaut/zarrscape/blob/main/docs/format.md) describes it fully, down to
reading a tile by hand.

## License

MIT. See [LICENSE](https://github.com/AnantGahlaut/zarrscape/blob/main/LICENSE).
